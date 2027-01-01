use crate::report::{self, RunMeta, Staged, save_merged};
use anyhow::{Context, Result};
use std::{env, fs, path::PathBuf, process::Command};
use vela::devtools::{Value, json, serde_json};

#[test]
pub fn paired_draw_counts_and_timestamps() -> Result<()> {
    use report::report_pair::{WARMUP, measure_pair};
    for frames in [1_u32, 7, 8, 9, 15, 480] {
        let mut turns = Vec::with_capacity(16);
        let results = measure_pair(
            &mut turns,
            frames,
            |turns, enabled| {
                turns.push((enabled, 0_u32));
                Ok(())
            },
            |turns| {
                let (enabled, draws) = turns.last_mut().context("draw before switch")?;
                *draws += 1;
                Ok(if *draws <= WARMUP {
                    [Some(99.); 3]
                } else {
                    [None, Some(0.), Some(if *enabled { 2. } else { 1. })]
                })
            },
        )?;
        assert_eq!(turns.len(), 2 * frames.min(8) as usize);
        let mut measured = [0; 2];
        for (i, &(enabled, draws)) in turns.iter().enumerate() {
            assert_eq!(enabled, i % 2 == 1);
            let expected = frames / 8 + u32::from((i as u32 / 2) < frames % 8);
            assert_eq!(draws, 12 + expected);
            measured[usize::from(enabled)] += draws - 12;
        }
        assert_eq!(measured, [frames; 2]);
        for (result, total) in results.into_iter().zip([1., 2.]) {
            assert_eq!(
                result,
                json!({"prepass_ms":null, "lighting_ms":0., "gpu_ms":total})
            );
        }
    }
    Ok(())
}

#[test]
pub fn only_unrendered_fields_fall_back() {
    let page = report::render_markdown(&json!({
        "metadata":{"hardware":{"adapter":"a|b","extra":"model"}},
        "garden":{"stages":[{"label":"row|`\n", "cpu_ms_p50":4.567, "gpu_ms_p50":{"total":null,"other":17}}]},
        "shaders":{"rows":[{"pipeline":"pipeline1","p50_ms":1.23,"tag":"tag1"},{"pipeline":"pipeline2","tag":"tag2"}]},
        "baked_light":{"live":{"gpu_ms":3.21,"extra":99},"bake_ms":"wrong type"},
        "gameplay":{"label_ns":[101,102,103,104],"offset_cell_ns":208},
        "pelagia":{"mode":"basin","asteroid":{"hits":230}},
        "post":{"rows":[{"label":"Off","custom":73}]},
        "volumetrics":{"unknown":20},
        "surface_shader":{"future":123},
        "terrain_shadows":{"modes":[],"other":42}
    }));
    for path in [
        "metadata.hardware.extra",
        "garden.stages[0].gpu_ms_p50.other",
        "shaders.rows[0].tag",
        "shaders.rows[1].tag",
        "baked_light.live.extra",
        "baked_light.bake_ms",
        "gameplay.label_ns[3]",
        "gameplay.offset_cell_ns",
        "pelagia.asteroid.hits",
        "post.rows[0].custom",
        "volumetrics.unknown",
        "surface_shader.future",
        "terrain_shadows.modes",
        "terrain_shadows.other",
    ] {
        assert_eq!(page.matches(path).count(), 1, "{path}: {page}");
    }
    for absent in [
        "metadata.hardware.adapter",
        "garden.stages[0].cpu_ms_p50",
        "garden.stages[0].gpu_ms_p50.total",
        "shaders.rows[0].pipeline",
        "shaders.rows[0].p50_ms",
        "baked_light.live.gpu_ms",
        "gameplay.label_ns[0]",
        "post.rows[0].label",
        "## Surface shader",
        "## Volumetric",
    ] {
        assert!(!page.contains(absent), "{absent}: {page}");
    }
    for text in [
        "a&#124;b",
        "row&#124;&#96;\\n",
        "4.567",
        "1.2300",
        "3.210",
        "wrong type",
        "104",
        "tag2",
    ] {
        assert_eq!(page.matches(text).count(), 1, "{text}: {page}");
    }
}

#[test]
pub fn unambiguous_paths_and_safe_markdown() {
    let page = report::render_markdown(&json!({
        "future": {"a.b":1, "a":{"b":2}, "items[0]":3, "items":[4,{"0":5},[],{}], "":null},
        "a|`\nb": {"[x]":"foo|``bar\n<b>*"}
    }));
    for text in [
        r#"future["a.b"]` | `1`"#,
        "future.a.b` | `2`",
        r#"future["items[0]"]` | `3`"#,
        "future.items[0]` | `4`",
        "future.items[1].0` | `5`",
        "future.items[2]` | `[]`",
        "future.items[3]` | `{}`",
        r#"future[""]` | `null`"#,
        r#"`` ["a\|`\nb"]["[x]"] ``"#,
        r#"``` "foo\|``bar\n<b>*" ```"#,
    ] {
        assert_eq!(page.matches(text).count(), 1, "{text}: {page}");
    }
    assert!(!page.contains("\nb"));
}

#[test]
pub fn fixture_tables_are_preserved() -> Result<()> {
    for stem in [
        "2026-12-25_5bfeb88_apple-m1-metal-aarch64",
        "2026-12-25_bf33a36_amd-radeon-graphics-radv-renoir-vulkan-x86-64",
        "2026-12-25_c97327d_apple-m1-metal-aarch64",
    ] {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("benchmarks")
            .join(stem);
        let root = serde_json::from_slice(&fs::read(base.with_extension("json"))?)?;
        let previous = fs::read_to_string(base.with_extension("md"))?.replace("\r\n", "\n");
        let page = report::render_markdown(&root);
        for (i, (old, new)) in previous.lines().zip(page.lines()).enumerate() {
            assert_eq!(old, new, "{stem} line {}", i + 1);
        }
        let extra = page
            .strip_prefix(&previous)
            .context("missing original tables")?;
        assert!(extra.contains("metadata.hardware.device_type"));
        assert!(!extra.contains("surface_shader.function.gpu_ms"));
    }
    Ok(())
}

pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(label: &str) -> Result<Self> {
        let dir = env::temp_dir().join(format!("vela-report-{}-{label}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }

    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
pub fn concurrent_merges() -> Result<()> {
    if let Ok(key) = env::var("VELA_TEST_REPORT_KEY") {
        return save_merged(
            &env::var("VELA_TEST_RECORD")?,
            Some(&env::var("VELA_TEST_PAGE")?),
            &RunMeta::default(),
            &key,
            &json!(key),
        );
    }
    let dir = Scratch::new("merge")?;
    let record = dir.path("real/run.json");
    let page = dir.path("pages/run.md");
    fs::create_dir(dir.path("real"))?;
    fs::write(&record, "{}")?;
    #[cfg(unix)]
    let alias = {
        let alias = dir.path("link.json");
        std::os::unix::fs::symlink(&record, &alias)?;
        alias
    };
    #[cfg(not(unix))]
    let alias = dir.path("real/../real/run.json");
    let exe = env::current_exe()?;
    let mut children = Vec::with_capacity(8);
    let lock = report::lock_directory(&dir.0.join("real"))?;
    for i in 0..8 {
        children.push(
            Command::new(&exe)
                .args(["--exact", "reports::concurrent_merges"])
                .env("VELA_TEST_REPORT_KEY", format!("section{i}"))
                .env(
                    "VELA_TEST_RECORD",
                    if i % 2 == 0 { &alias } else { &record },
                )
                .env("VELA_TEST_PAGE", &page)
                .stdout(std::process::Stdio::piped())
                .spawn()?,
        );
    }
    drop(lock);
    for child in children {
        let result = child.wait_with_output()?;
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stdout)
        );
    }
    let root: Value = serde_json::from_slice(&fs::read(&record)?)?;
    for i in 0..8 {
        let key = format!("section{i}");
        assert_eq!(root[&key], key);
    }
    assert_eq!(fs::read_to_string(page)?, report::render_markdown(&root));
    #[cfg(unix)]
    assert!(fs::symlink_metadata(alias)?.is_symlink());
    Ok(())
}

#[test]
pub fn reject_bad_records_and_collisions() -> Result<()> {
    let dir = Scratch::new("invalid")?;
    let record = dir.path("run.json");
    let page = dir.path("run.md");
    let save = |p: &str| save_merged(&record, Some(p), &RunMeta::default(), "x", &json!(1));
    assert!(save(&record).is_err());
    assert!(!dir.0.join("run.json").try_exists()?);
    fs::write(&page, "old page")?;
    for bytes in [b"".as_slice(), b"{", b"[]", b"null", b"false", b"\xff"] {
        fs::write(&record, bytes)?;
        assert!(save(&page).is_err());
        assert_eq!(fs::read(&record)?, bytes);
        assert_eq!(fs::read_to_string(&page)?, "old page");
    }
    fs::write(&record, "{}")?;
    fs::hard_link(&record, dir.path("hard"))?;
    assert!(save(&dir.path("hard")).is_err());
    assert!(save(&dir.path("./run.json")).is_err());
    assert!(save(&dir.path("run.md/child")).is_err());
    fs::create_dir(dir.path("directory"))?;
    assert!(save(&dir.path("directory")).is_err());
    assert_eq!(fs::read(&record)?, b"{}");
    Ok(())
}

#[test]
pub fn publication_failures() -> Result<()> {
    let dir = Scratch::new("failures")?;
    let record = dir.0.join("run.json");
    let page = dir.0.join("run.md");
    fs::write(&record, "{}")?;
    fs::write(&page, "old")?;
    for late in [false, true] {
        let json = Staged::write(&record, "{\"new\":1}", Some(&page))?;
        let md = Staged::write(&page, "new", Some(&record))?;
        let temps = [json.temporary.clone(), md.temporary.clone()];
        fs::remove_file(&temps[usize::from(late)])?;
        let err = report::commit_pair(json, Some(md))
            .err()
            .context("rename should fail")?
            .to_string();
        assert_eq!(
            err.contains("JSON saved") && err.contains("Markdown not updated"),
            late
        );
        assert_eq!(
            fs::read_to_string(&record)?,
            if late { "{\"new\":1}" } else { "{}" }
        );
        assert_eq!(fs::read_to_string(&page)?, "old");
        for path in temps {
            assert!(!path.try_exists()?);
        }
    }
    Ok(())
}

#[test]
pub fn preserve_siblings_and_permissions() -> Result<()> {
    let dir = Scratch::new("siblings")?;
    let record = dir.path("run.json");
    let page = dir.path("run.md");
    for path in [&record, &page] {
        fs::write(path, "{}")?;
        fs::write(format!("{path}.tmp"), "other")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        }
    }
    save_merged(&record, Some(&page), &RunMeta::default(), "x", &json!(1))?;
    for path in [&record, &page] {
        assert_eq!(fs::read_to_string(format!("{path}.tmp"))?, "other");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(path)?.permissions().mode() & 0o777, 0o600);
        }
    }
    Ok(())
}

#[cfg(unix)]
#[test]
pub fn follow_links_but_never_replace_dangling_ones() -> Result<()> {
    use std::os::unix::fs::symlink;
    let dir = Scratch::new("links")?;
    let record = dir.path("run.json");
    let page = dir.path("run.md");
    let link = dir.path("link");
    fs::write(&record, "{}")?;
    symlink(&page, &link)?;
    let save = |j: &str, m: &str| save_merged(j, Some(m), &RunMeta::default(), "x", &json!(1));
    assert!(save(&link, &page).is_err());
    assert!(save(&record, &link).is_err());
    assert_eq!(fs::read(&record)?, b"{}");
    fs::write(&page, "old")?;
    save(&record, &link)?;
    assert!(fs::symlink_metadata(&link)?.is_symlink());
    assert!(fs::read_to_string(&page)?.contains("Vela Benchmark"));
    symlink(&record, dir.path("same"))?;
    assert!(save(&record, &dir.path("same")).is_err());
    Ok(())
}

#[test]
pub fn compare_and_merge_require_matching_features() -> Result<()> {
    let dir = Scratch::new("features")?;
    let record = dir.path("00.json");
    let run = RunMeta {
        features: vec!["showcase".into(), "ibl".into()],
        ..Default::default()
    };
    let save = |path: &str, name: &str| save_merged(path, None, &run, name, &json!(1));
    save(&record, "first")?;
    save(&record, "second")?;
    let compare = |path: &str| report::resolve_comparison(path, &run.features);
    let (_, merged) = compare(&record)?;
    assert_eq!(merged["metadata"]["features"], json!(["ibl", "showcase"]));
    assert_eq!(merged["first"], 1);
    assert_eq!(merged["second"], 1);

    // A later record with different or missing features must be skipped, never overwritten.
    for (name, metadata) in [
        ("01.json", json!({"features":["ibl"]})),
        ("02.json", json!({})),
    ] {
        let path = dir.path(name);
        let original = serde_json::to_vec(&json!({"metadata":metadata, "old":1}))?;
        fs::write(&path, &original)?;
        assert!(compare(&path).is_err());
        assert!(save(&path, "new").is_err());
        assert_eq!(fs::read(path)?, original);
    }
    let directory = dir.0.to_str().context("directory path")?;
    assert_eq!(compare(directory)?.0, record);
    fs::remove_file(record)?;
    assert!(compare(directory).is_err());
    Ok(())
}
