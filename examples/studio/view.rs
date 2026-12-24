//! The UI is a pure projection of Model. Only reduce() changes control values.
use std::fmt::Write;
use vela::ui::{Color, Painter, Rect, kit::*};

pub const TONES: [Color; 4] = [
    [255, 94, 46, 255],
    [98, 80, 255, 255],
    [16, 196, 172, 255],
    [255, 60, 132, 255],
];
pub const SCENES: [&str; 3] = ["Solstice", "Glacier", "Mirage"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Msg {
    Scene(usize),
    Tint(usize),
    Theme,
    Play,
    Name,
    Stars,
    Reflections,
    Mist,
    Elevation,
    Reset,
    Cancel,
    Confirm,
    Details,
    Speed(usize),
    Grid,
    Viewport,
}

pub struct Model {
    pub day: bool,
    pub playing: bool,
    pub scene: usize,
    pub tone: usize,
    pub name: Editor,
    pub stars: bool,
    pub reflections: bool,
    pub grid: bool,
    pub mist: f32,
    pub elevation: f32,
    pub phase: f32,
    pub speed: usize,
    pub details: bool,
    pub confirming: bool,
    pub wave: [f32; 96],
    pub readouts: [String; 4],
}
impl Default for Model {
    fn default() -> Self {
        let mut name = Editor::default();
        name.apply(Command::Insert("Golden hour"));
        Self {
            day: false,
            playing: true,
            scene: 0,
            tone: 0,
            name,
            stars: true,
            reflections: true,
            grid: false,
            mist: 0.32,
            elevation: 0.64,
            phase: 0.,
            speed: 1,
            details: true,
            confirming: false,
            wave: [0.; 96],
            readouts: std::array::from_fn(|_| String::with_capacity(48)),
        }
    }
}
impl Model {
    pub fn palette(&self) -> Palette {
        if self.day {
            Palette {
                accent: mix([0, 0, 0, 255], TONES[self.tone], 0.24),
                ..Palette::DAY
            }
        } else {
            Palette {
                accent: TONES[self.tone],
                ..Palette::NIGHT
            }
        }
    }
    pub fn reduce(&mut self, event: Event<'_, Msg>) {
        use Msg::*;
        match event {
            Event::Click(Scene(i)) => {
                self.scene = i;
                self.tone = [0, 2, 3][i];
                self.elevation = [0.64, 0.82, 0.43][i];
                self.mist = [0.32, 0.55, 0.18][i];
                self.name.value.clear();
                self.name.apply(Command::Insert(
                    ["Golden hour", "Polar drift", "After the rain"][i],
                ));
            }
            Event::Click(Tint(i)) => self.tone = i,
            Event::Click(Speed(i)) => self.speed = i,
            Event::Click(Theme) => self.day = !self.day,
            Event::Click(Play) => self.playing = !self.playing,
            Event::Click(Stars) => self.stars = !self.stars,
            Event::Click(Reflections) => self.reflections = !self.reflections,
            Event::Click(Grid) => self.grid = !self.grid,
            Event::Click(Details) => self.details = !self.details,
            Event::Click(Reset) => self.confirming = true,
            Event::Click(Cancel) => self.confirming = false,
            Event::Click(Confirm) => {
                self.confirming = false;
                self.stars = true;
                self.reflections = true;
                self.grid = false;
                self.reduce(Event::Click(Scene(self.scene)));
            }
            Event::Change(Elevation, v) => self.elevation = v,
            Event::Change(Mist, v) => self.mist = v,
            Event::Edit(Name, command) => self.name.apply(command),
            Event::Drag(Viewport, drag) if drag.phase != DragPhase::Cancel => {
                self.elevation = unit(self.elevation - drag.delta[1] / 300.);
                self.mist = unit(self.mist + drag.delta[0] / 300.);
            }
            _ => (),
        }
    }
    pub fn advance(&mut self, dt: f32, fps: f64, ui_us: f64, quads: usize) -> std::fmt::Result {
        if self.playing {
            self.phase = (self.phase + dt * [0.5, 1., 2.][self.speed]).rem_euclid(120.);
        }
        for (i, v) in self.wave.iter_mut().enumerate() {
            let x = i as f32 * 0.17 + self.phase;
            *v = (x.sin() * (x * 1.3).cos()).abs() * 0.78 + 0.12;
        }
        let [alt, mist, stats, clock] = &mut self.readouts;
        alt.clear();
        mist.clear();
        stats.clear();
        clock.clear();
        write!(alt, "{:02.0}%", self.elevation * 100.)?;
        write!(mist, "{:02.0}%", self.mist * 100.)?;
        write!(
            stats,
            "{fps:.0} FPS   /   UI {ui_us:.1} us   /   {quads} quads"
        )?;
        write!(
            clock,
            "{:02}:{:02}",
            self.phase as u32 / 60,
            self.phase as u32 % 60
        )
    }
}

pub fn setting<'a>(label: &'a str, value: f32, readout: &'a str, id: Msg) -> impl View<Msg> + 'a {
    column((
        row((text(label), spacer(), badge(readout))),
        slider(value, id).step(0.01),
    ))
    .gap(3.)
}

pub fn inspector(m: &Model) -> impl View<Msg> + '_ {
    card((
        row((
            heading("Atmosphere").scale(2.),
            spacer(),
            button("Reset", Msg::Reset).scale(1.25).inset(10., 8.),
        )),
        field(&m.name, "Scene name", Msg::Name),
        row((
            caption("PALETTE"),
            spacer(),
            each(
                TONES
                    .into_iter()
                    .enumerate()
                    .map(|(i, c)| swatch(c, m.tone == i, Msg::Tint(i))),
            ),
        ))
        .gap(6.),
        divider(),
        setting("Sun height", m.elevation, &m.readouts[0], Msg::Elevation),
        setting("Haze", m.mist, &m.readouts[1], Msg::Mist),
        divider(),
        switch("Starlight", m.stars, Msg::Stars),
        switch("Reflections", m.reflections, Msg::Reflections),
        disclosure("Guides", m.details, Msg::Details),
        m.details
            .then(|| checkbox("Rule of thirds", m.grid, Msg::Grid)),
    ))
    .width(352.)
    .gap(13.)
}

pub fn preview(m: &Model) -> impl View<Msg> + '_ {
    let title = if m.name.value.is_empty() {
        "Untitled"
    } else {
        &m.name.value
    };
    let end = title.char_indices().nth(20).map_or(title.len(), |(i, _)| i);
    card((
        row((
            heading(&title[..end]),
            spacer(),
            badge(if m.playing { "LIVE" } else { "STILL" }),
        )),
        canvas_drag(0, Msg::Viewport).height(314.).grow(1.),
        row((
            primary(if m.playing { "Pause" } else { "Play" }, Msg::Play).width(104.),
            waveform(&m.wave).grow(1.).height(36.),
            text(&m.readouts[3]),
        ))
        .gap(18.),
        progress(m.phase / 120.).height(5.),
        row((
            caption("TIME SCALE"),
            each(
                ["0.5x", "1x", "2x"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| chip(s, m.speed == i, Msg::Speed(i)).disabled(!m.playing)),
            ),
            spacer(),
            caption("LOOP   02:00"),
        )),
    ))
    .grow(1.)
    .width(530.)
    .gap(18.)
}

pub fn studio(m: &Model, compact: bool) -> impl View<Msg> + '_ {
    let scenes = || {
        tabs(each(
            SCENES
                .into_iter()
                .enumerate()
                .map(|(i, s)| tab(s, i == m.scene, Msg::Scene(i))),
        ))
    };
    let page = column((
        row((
            avatar("F").scale(2.),
            heading("FARLIGHT").scale(2.),
            spacer(),
            (!compact).then(scenes),
            spacer(),
            button(if m.day { "Dark mode" } else { "Light mode" }, Msg::Theme),
        )),
        compact.then(scenes),
        (!compact).then(|| {
            row((preview(m), inspector(m)))
                .align(Align::Stretch)
                .grow(1.)
                .gap(20.)
        }),
        compact.then(|| column((preview(m), inspector(m))).grow(1.).gap(16.)),
        row((
            keycap("TAB"),
            caption("Select"),
            keycap("< >"),
            caption("Adjust"),
            spacer(),
            caption(&m.readouts[2]),
        )),
    ))
    .padding(28.)
    .gap(20.);
    layers((
        page,
        m.confirming.then(|| {
            dialog(
                Msg::Cancel,
                (
                    row((badge("SCENE"), spacer(), keycap("ESC"))),
                    heading("Reset atmosphere?").scale(2.),
                    caption("Replace the name, colors and lighting\nwith the original preset."),
                    divider(),
                    row((
                        button("Keep edits", Msg::Cancel),
                        spacer(),
                        primary("Reset", Msg::Confirm),
                    )),
                ),
            )
            .width(440.)
        }),
    ))
}

/// A tiny procedural landscape, entirely in the HUD's one instanced draw.
pub fn landscape(m: &Model, p: &mut impl Painter, [x, y, w, h]: Rect) {
    let tone = TONES[m.tone];
    let night = [[8, 6, 32, 255], [3, 20, 48, 255], [21, 4, 41, 255]][m.scene];
    let sun = mix(tone, [255, 222, 138, 255], 0.76);
    let sky = mix(tone, sun, m.mist * 0.55);
    let horizon = y + h * 0.74;
    let cx = x + w * (0.58 + 0.05 * (m.phase * 0.25).sin());
    let cy = y + h * (0.64 - m.elevation * 0.39);
    p.panel([x, y, w, h], Paint::gradient(night, sky, 12.));
    if m.stars {
        for i in 0..78 {
            let dx = ((i * 71 + 5) % 157) as f32 / 157.;
            let dy = ((i * i * 31 + 13) % 103) as f32 / 220.;
            let size = 1.6 + (m.phase * 1.3 + i as f32).sin() * 0.8;
            p.rect(
                [x + 12. + dx * (w - 24.), y + 10. + dy * h, size, size],
                [255, 231, 215, 170],
            );
        }
    }
    let r = h.min(w) * 0.17;
    for i in (1..=4).rev() {
        let d = r + (cy - y - r).min(r * 0.8) * i as f32 * 0.25;
        p.panel(
            [cx - d, cy - d, 2. * d, 2. * d],
            Paint::solid([tone[0], tone[1], tone[2], 16], d),
        );
    }
    p.panel(
        [cx - r, cy - r, 2. * r, 2. * r],
        Paint::gradient([255, 240, 172, 255], tone, r),
    );
    let water = [3, 5, 18, 255];
    let count = (w / 3.).ceil() as usize;
    let step = w / count as f32;
    for layer in 0..3 {
        let depth = layer as f32;
        let color = mix(night, sky, (0.33 - depth * 0.15) * (0.5 + m.mist));
        for i in 0..count {
            let u = i as f32 / count as f32;
            let t = u * (12. + m.scene as f32 * 3.) + depth * 2.5 + m.phase * 0.035;
            let ridge = 0.13 * (t * 0.67).sin()
                + 0.05 * (t * 1.6).cos()
                + 0.017 * (t * 4.1).sin()
                + 0.009 * (t * 10.5).cos();
            let peak = (0.22 - depth * 0.065 + ridge * (1. - depth * 0.12)).max(0.01) * h;
            p.rect(
                [x + i as f32 * step, horizon - peak, step + 0.25, peak + 1.],
                color,
            );
        }
    }
    p.panel(
        [x, horizon, w, h * 0.26],
        Paint::gradient(mix(night, tone, 0.24), water, 0.),
    );
    if m.reflections {
        for i in 0..35 {
            let v = i as f32 / 35.;
            let a = v * 70. + m.phase * 1.4;
            let width = r * (1.1 + 0.5 * a.sin()) * (1. - v * 0.8);
            let mut c = mix(sun, tone, v);
            c[3] = (180. * (1. - v)) as u8;
            p.rect(
                [
                    cx - width * 0.5 + r * 0.32 * (a * 2.3).cos(),
                    horizon + v * h * 0.26,
                    width,
                    1.5,
                ],
                c,
            );
        }
    }
    if m.grid {
        for i in [1., 2.] {
            p.rect([x + w * i / 3., y, 1., h], [255, 255, 255, 92]);
            p.rect([x, y + h * i / 3., w, 1.], [255, 255, 255, 92]);
        }
    }
}
