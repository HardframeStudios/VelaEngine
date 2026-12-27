//! `examples/web` on `vela-web`: built, baked, served, and judged by `host.html`.
use crate::{
    Outcome, SOFTWARE_VERDICT, VERDICT, build_page, judge, package, run,
    server::{Server, Site},
    target,
};
use std::{env, fs, path::PathBuf, process::Command, thread};

/// Each file of the example, for each family of compressed textures a browser may have.
pub const FILES: [&str; 2] = ["court", "statue"];
pub const PROFILES: [&str; 2] = ["bc", "astc"];

/// A ratio of pixels that is not whole shows sizes that are rounded wrong.
pub const PIXEL_RATIO: &str = "--force-device-scale-factor=1.5";

/// The directory with the built example.
pub fn site() -> Outcome<PathBuf> {
    if let Some(built) = env::var_os("VELA_WEB_SITE") {
        return Ok(built.into());
    }
    let site = target().join("web-host");
    build_page("vela-web-example", &[], &site)?;
    let mut bake = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    bake.current_dir(package().join("../.."))
        .args(["build", "-j", "6", "-p", "vela-bake"])
        .args(["--features", "profile-astc"]);
    run(&mut bake)?;
    let tool = target()
        .join("debug")
        .join(format!("vela-bake{}", env::consts::EXE_SUFFIX));
    for file in FILES {
        let source = package().join(format!("../../examples/web/assets/{file}.gltf"));
        for profile in PROFILES {
            run(Command::new(&tool)
                .arg(&source)
                .arg(site.join(format!("{file}.{profile}.vela")))
                .args(["--profile", profile]))?;
        }
    }
    Ok(site)
}

pub fn check(software: bool) -> Outcome<String> {
    let dir = site()?;
    let shots = target().join("web-shots");
    let server = Server::start(Site {
        index: include_str!("host.html").into(),
        dir,
        shots: Some(shots.clone()),
    })?;
    let limit = if software { SOFTWARE_VERDICT } else { VERDICT };
    let seen = judge(&server, software, false, &[PIXEL_RATIO], limit)?;
    Ok(format!("{seen}. Pictures: {}", shots.display()))
}

pub fn serve() -> Outcome<String> {
    let dir = site()?;
    let index = fs::read_to_string(package().join("../../examples/web/index.html"))?;
    let server = Server::start(Site {
        index,
        dir,
        shots: None,
    })?;
    println!("{}", server.url);
    loop {
        thread::park();
    }
}
