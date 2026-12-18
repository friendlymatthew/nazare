use anyhow::{Context, Result, ensure};
use plotters::{
    prelude::*,
    style::text_anchor::{HPos, Pos, VPos},
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

const BLUE: RGBColor = RGBColor(25, 99, 193);
const ORANGE: RGBColor = RGBColor(237, 153, 30);
const INK: RGBColor = RGBColor(21, 42, 65);
const MUTED: RGBColor = RGBColor(72, 93, 111);

pub fn home() -> PathBuf {
    if let Some(home) = env::var_os("CRITERION_HOME") {
        return home.into();
    }

    PathBuf::from(env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into()))
        .join("criterion")
}

fn estimate(path: &Path, start: SystemTime) -> Result<Option<f64>> {
    if !path.try_exists()? || path.metadata()?.modified()? < start {
        return Ok(None);
    }

    let json: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;

    // Match Criterion's typical estimate for linear and flat sampling.
    let ns = json["slope"]["point_estimate"]
        .as_f64()
        .or_else(|| json["mean"]["point_estimate"].as_f64())
        .with_context(|| format!("missing estimate in {}", path.display()))?;

    ensure!(
        ns.is_finite() && ns > 0.,
        "invalid estimate in {}",
        path.display()
    );

    Ok(Some(ns / 1e6))
}

pub fn report(
    suite: &str,
    queries: &[(u32, &str)],
    start: SystemTime,
    config: &[String; 3],
) -> Result<()> {
    let dir = home().join(suite);
    let mut rows = Vec::new();

    for &(q, _) in queries {
        let read = |engine: &str| {
            estimate(
                &dir.join(format!("{engine}/q{q}/new/estimates.json")),
                start,
            )
        };

        if let (Some(ours), Some(duck)) = (read("nazare")?, read("duckdb")?) {
            rows.push((q, ours, duck));
        }
    }

    if rows.is_empty() {
        return Ok(());
    }

    rows.sort_by_key(|r| r.0);

    let report = dir.join("report");

    fs::create_dir_all(&report)?;

    let path = report.join("comparison.svg");
    let [workload, host, duckdb] = config;
    let title = format!("{workload} benchmarks — Nazare vs. DuckDB on {host}");

    draw(&path, &rows, &title, duckdb)?;
    eprintln!("Paired query chart: {}", path.display());

    let index = report.join("index.html");

    if index.try_exists()? && index.metadata()?.modified()? >= start {
        let html = fs::read_to_string(&index)?;
        let image = r#"<a href="comparison.svg"><img src="comparison.svg" width="100%" alt="Prepared query times for Nazare and DuckDB"></a>"#;

        if !html.contains(image) {
            fs::write(index, html.replacen("</h2>", &format!("</h2>\n{image}"), 1))?;
        }
    }

    Ok(())
}

fn ratio(x: f64) -> String {
    if x < 0.01 {
        format!("{x:.2e}×")
    } else {
        format!("{x:.2}×")
    }
}

fn draw(path: &Path, rows: &[(u32, f64, f64)], title: &str, duckdb: &str) -> Result<()> {
    let width = (rows.len() as i32 * 82 + 136).max(1600);
    let canvas = SVGBackend::new(path, (width as u32, 957)).into_drawing_area();

    canvas.fill(&WHITE)?;

    let (heading, root) = canvas.split_vertically(80);
    let size = ((width - 64) * 2 / title.chars().count() as i32).min(44);
    let font = ("Times New Roman", size, FontStyle::Bold)
        .into_font()
        .color(&INK)
        .pos(Pos::new(HPos::Center, VPos::Center));

    heading.draw_text(title, &font, (width / 2, 45))?;

    let text = |s: &str, x, y, size, color: RGBColor, bold, anchor| {
        let style = if bold {
            FontStyle::Bold
        } else {
            FontStyle::Normal
        };

        let font = ("Arial", size, style)
            .into_font()
            .color(&color)
            .pos(Pos::new(anchor, VPos::Center));

        root.draw_text(s, &font, (x, y))
    };

    use HPos::*;
    text("Execution time (ms)", 32, 39, 28, INK, true, Left)?;

    // Reserve space for the full live DuckDB configuration on narrow charts.
    for (x, color, name) in [
        (width - 1280, BLUE, "Nazare"),
        (width - 1130, ORANGE, duckdb),
    ] {
        root.draw(&Rectangle::new([(x, 28), (x + 26, 50)], color.filled()))?;
        text(name, x + 36, 39, 21, INK, true, Left)?;
    }

    let max = rows.iter().map(|&(_, a, b)| a.max(b)).fold(0., f64::max);
    let unit = 10f64.powf((max / 5.).log10().floor());

    let step = [1., 2., 2.5, 5., 10.]
        .into_iter()
        .map(|s| s * unit)
        .find(|&s| s * 6. >= max)
        .unwrap_or(10. * unit);

    let ticks = (max / step).ceil() as i32;
    let decimals = (-(step.log10().floor() as i32) + 1).max(0) as usize;
    let left = 100;
    let right = width - 36;
    let bottom = 686;
    let y = |v: f64| bottom - (v * 570. / (step * ticks as f64)).round() as i32;

    for i in 0..=ticks {
        let v = i as f64 * step;
        let label = format!("{v:.decimals$}");

        let label = if decimals > 0 {
            label.trim_end_matches('0').trim_end_matches('.')
        } else {
            &label
        };

        text(label, left - 16, y(v), 23, MUTED, false, Right)?;

        let color = if i == 0 {
            MUTED
        } else {
            RGBColor(215, 224, 230)
        };

        root.draw(&PathElement::new(
            [(left, y(v)), (right, y(v))],
            color.stroke_width(2),
        ))?;
    }

    let pitch = (right - left) as f64 / rows.len() as f64;
    let bar = (pitch * 0.33).round().min(65.) as i32;

    text("Speedup", left - 8, 767, 20, BLUE, true, Right)?;

    for (i, &(q, a, b)) in rows.iter().enumerate() {
        let x = left + ((i as f64 + 0.5) * pitch).round() as i32;

        for (x0, v, color) in [(x - bar - 2, a, BLUE), (x + 2, b, ORANGE)] {
            root.draw(&Rectangle::new(
                [(x0, y(v)), (x0 + bar, bottom - 1)],
                color.filled(),
            ))?;
        }

        text(&format!("Q{q}"), x, 720, 24, INK, true, Center)?;
        text(
            &ratio(b / a),
            x,
            767,
            if b / a < 0.01 { 16 } else { 20 },
            BLUE,
            true,
            Center,
        )?;
    }

    root.draw(&PathElement::new(
        [(32, 804), (width - 32, 804)],
        RGBColor(213, 220, 226),
    ))?;
    text(
        "Prepared query execution only. Speedup = DuckDB time / Nazare time.",
        32,
        838,
        22,
        MUTED,
        false,
        Left,
    )?;
    canvas.present()?;

    Ok(())
}
