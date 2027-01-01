//! A single reusable job. No frame backlog or waiting for a free slot during a
//! frame. Dropping the worker closes its channels and joins the thread cleanly.
use crate::{Endpoint, Model};
use anyhow::{Result, ensure};
use ort::value::{PrimitiveTensorElementType, Shape};
use std::{
    fmt::Debug,
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
    thread,
    time::Duration,
};
use vela_time::Instant;

pub struct Worker<T> {
    pub idle: Option<T>,
    pub send: Option<SyncSender<T>>,
    pub done: Option<Receiver<Result<T>>>,
    pub thread: Option<thread::JoinHandle<()>>,
    pub stopped: bool,
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.stopped = true;
        self.send = None;
        self.done = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl<T: Send + 'static> Worker<T> {
    pub fn spawn(
        slot: T,
        mut run: impl FnMut(&mut T) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        let (send, input) = mpsc::sync_channel(1);
        let (output, done) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("vela-onnx".into())
            .spawn(move || {
                while let Ok(mut slot) = input.recv() {
                    let result = run(&mut slot).map(|()| slot);
                    let failed = result.is_err();
                    if output.send(result).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Self {
            idle: Some(slot),
            send: Some(send),
            done: Some(done),
            thread: Some(thread),
            stopped: false,
        })
    }

    /// `fill` is not called if the previous job is running or uncollected.
    pub fn try_submit(&mut self, fill: impl FnOnce(&mut T)) -> Result<bool> {
        if self.stopped {
            anyhow::bail!("ONNX worker stopped");
        }
        let Some(send) = self.send.as_ref() else {
            self.stopped = true;
            anyhow::bail!("ONNX worker stopped");
        };
        let Some(mut slot) = self.idle.take() else {
            return Ok(false);
        };
        fill(&mut slot);
        match send.try_send(slot) {
            Ok(()) => Ok(true),
            Err(TrySendError::Full(slot)) => {
                self.idle = Some(slot);
                Ok(false)
            }
            Err(TrySendError::Disconnected(_)) => {
                self.stopped = true;
                anyhow::bail!("ONNX worker stopped");
            }
        }
    }

    pub fn poll(&mut self) -> Result<Option<&T>> {
        if self.stopped {
            anyhow::bail!("ONNX worker stopped");
        }
        let Some(done) = self.done.as_ref() else {
            self.stopped = true;
            anyhow::bail!("ONNX worker stopped");
        };
        match done.try_recv() {
            Ok(Ok(slot)) => Ok(Some(self.idle.insert(slot))),
            Ok(Err(error)) => {
                self.stopped = true;
                Err(error)
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                self.stopped = true;
                anyhow::bail!("ONNX worker stopped");
            }
        }
    }

    /// For loading, offline processing and tests only. Never wait inside a frame.
    pub fn wait(&mut self) -> Result<&T> {
        ensure!(!self.stopped, "ONNX worker stopped");
        ensure!(self.idle.is_none(), "no outstanding ONNX job");
        let Some(done) = self.done.as_ref() else {
            self.stopped = true;
            anyhow::bail!("ONNX worker stopped");
        };
        match done.recv() {
            Ok(Ok(slot)) => Ok(self.idle.insert(slot)),
            Ok(Err(error)) => {
                self.stopped = true;
                Err(error)
            }
            Err(_) => {
                self.stopped = true;
                anyhow::bail!("ONNX worker stopped");
            }
        }
    }
}

pub struct Prediction<T> {
    pub tick: u64,
    pub input: Vec<T>,
    pub output: Vec<T>,
    pub elapsed: Duration,
}

pub struct Inference<T> {
    pub endpoint: Endpoint,
    pub fallback: Option<String>,
    pub input_shape: Shape,
    pub output_shape: Shape,
    pub worker: Worker<Prediction<T>>,
}

impl Model {
    pub fn worker<T: PrimitiveTensorElementType + Default + Debug + Copy + Send + 'static>(
        self,
    ) -> Result<Inference<T>> {
        let mut model = crate::Fixed::new::<T>(self.session)?;
        let slot = Prediction {
            tick: 0,
            input: vec![T::default(); model.shape.num_elements()],
            output: vec![T::default(); model.output.num_elements()],
            elapsed: Duration::ZERO,
        };
        Ok(Inference {
            endpoint: self.endpoint,
            fallback: self.fallback,
            input_shape: model.shape.clone(),
            output_shape: model.output.clone(),
            worker: Worker::spawn(slot, move |job| {
                let start = Instant::now();
                let values = model.predict(&job.input)?;
                job.output
                    .copy_from_slice(values[0].try_extract_tensor::<T>()?.1);
                job.elapsed = start.elapsed();
                Ok(())
            })?,
        })
    }
}

impl<T: Send + 'static> Inference<T> {
    pub fn try_submit(&mut self, tick: u64, fill: impl FnOnce(&mut [T])) -> Result<bool> {
        self.worker.try_submit(|job| {
            job.tick = tick;
            fill(&mut job.input);
        })
    }

    pub fn poll(&mut self) -> Result<Option<&Prediction<T>>> {
        self.worker.poll()
    }

    pub fn wait(&mut self) -> Result<&Prediction<T>> {
        self.worker.wait()
    }
}
