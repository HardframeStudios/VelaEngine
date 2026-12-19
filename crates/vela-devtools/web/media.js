'use strict';

function configureCapture() {
  const video = $('format').value === 'video';
  const comic = $('format').value === 'comic';
  for (const id of ['frames', 'skip', 'columns', 'fps']) {
    const show = id === 'fps' ? video : id === 'columns' ? comic : video || comic;
    $(id).disabled = !show;
    $(id).parentElement.hidden = !show;
  }
  $('frames').max = video ? 600 : 32;
  $('columns').max = $('frames').value;
  $('captureHint').textContent = video
    ? 'Records upcoming frames, without audio. Requires FFmpeg. Increase skip if the encoder falls behind.'
    : comic ? 'Upcoming frames, left to right. Skip 2 takes frames 1, 4, 7… Maximum 32 megapixels.'
    : 'Saves the next rendered frame, including the HUD.';
}

async function captureMedia(tool, args) {
  const status = $('captureStatus');
  $('download').disabled = true;
  status.textContent = 'Capturing…';
  try {
    const response = await fetch(`/api/${tool}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(args),
    });
    if (!response.ok) throw Error((await response.json()).error || response.statusText);
    const url = URL.createObjectURL(await response.blob());
    anchorDownload(url, `vela-${tool}-${Date.now()}.${tool === 'video' ? 'mp4' : 'png'}`);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = 'Capture downloaded.';
  } catch (error) {
    status.textContent = error.message;
    notify(error.message);
  } finally {
    $('download').disabled = false;
  }
}

$('record').onclick = () => {
  configureCapture();
  $('media').showModal();
};
$('dismiss').onclick = () => $('media').close();
$('captureForm').oninput = configureCapture;
$('captureForm').onsubmit = (event) => {
  event.preventDefault();
  const args = {};
  for (const field of event.target.querySelectorAll('input:enabled')) args[field.id] = field.valueAsNumber;
  captureMedia($('format').value, args);
};
