use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::math::Mat;

#[derive(Clone, Copy)]
pub enum LegendPos {
    TopLeft,
    TopRight,
    BottomLeft,
}

#[derive(Clone, Copy)]
pub enum Marker {
    None,
    Circle,
    Square,
    Triangle,
}

pub struct Series {
    pub label: String,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub color: &'static str,
    pub dashed: bool,
    pub marker: Marker,
}

pub struct Panel {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub log_y: bool,
    pub legend: LegendPos,
    pub series: Vec<Series>,
}

fn draw_marker(svg: &mut String, marker: Marker, x: f64, y: f64, color: &str) {
    match marker {
        Marker::None => {}
        Marker::Circle => {
            let _ = writeln!(
                svg,
                r##"<circle cx="{x:.1}" cy="{y:.1}" r="3.4" fill="{color}"/>"##
            );
        }
        Marker::Square => {
            let _ = writeln!(
                svg,
                r##"<rect x="{:.1}" y="{:.1}" width="6.2" height="6.2" fill="{color}"/>"##,
                x - 3.1,
                y - 3.1
            );
        }
        Marker::Triangle => {
            let _ = writeln!(
                svg,
                r##"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="{color}"/>"##,
                x,
                y - 3.8,
                x - 3.5,
                y + 3.0,
                x + 3.5,
                y + 3.0
            );
        }
    }
}

fn render_line_panel(svg: &mut String, panel: &Panel, ox: f64, oy: f64, w: f64, h: f64) {
    let ml = 68.0;
    let mr = 18.0;
    let mt = 34.0;
    let mb = 46.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let px0 = ox + ml;
    let py0 = oy + mt;

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;

    for s in &panel.series {
        for (&x, &y) in s.xs.iter().zip(&s.ys) {
            let yv = if panel.log_y { y.max(1e-12).log10() } else { y };
            if !yv.is_finite() {
                continue;
            }
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(yv);
            ymax = ymax.max(yv);
        }
    }
    if (xmax - xmin).abs() < 1e-12 {
        xmax += 1.0;
    }
    if (ymax - ymin).abs() < 1e-12 {
        ymax += 1.0;
    }
    let xpad = 0.04 * (xmax - xmin);
    xmin -= xpad;
    xmax += xpad;
    let ypad = 0.07 * (ymax - ymin);
    ymin -= ypad;
    ymax += ypad;

    let _ = writeln!(
        svg,
        r##"<rect x="{px0:.1}" y="{py0:.1}" width="{pw:.1}" height="{ph:.1}" fill="#ffffff" stroke="#222222" stroke-width="1"/>"##
    );

    // Сетка и подписи X
    let nx_ticks = 5;
    for i in 0..=nx_ticks {
        let frac = i as f64 / nx_ticks as f64;
        let xv = (xmin + xpad) + frac * ((xmax - xpad) - (xmin + xpad));
        let gx = px0 + (xv - xmin) / (xmax - xmin) * pw;
        let _ = writeln!(
            svg,
            r##"<line x1="{gx:.1}" y1="{py0:.1}" x2="{gx:.1}" y2="{:.1}" stroke="#e5e7eb" stroke-width="0.9"/>"##,
            py0 + ph
        );
        let _ = writeln!(
            svg,
            r##"<line x1="{gx:.1}" y1="{:.1}" x2="{gx:.1}" y2="{:.1}" stroke="#222222" stroke-width="1"/>"##,
            py0 + ph,
            py0 + ph + 4.0
        );
        let label = if (xv - xv.round()).abs() < 0.05 {
            format!("{:.0}", xv.round())
        } else {
            format!("{xv:.1}")
        };
        let _ = writeln!(
            svg,
            r##"<text x="{gx:.1}" y="{:.1}" text-anchor="middle" font-size="10.5" fill="#222222">{label}</text>"##,
            py0 + ph + 16.0
        );
    }

    // Сетка и подписи Y (чистые степени 10 для log_y)
    if panel.log_y {
        let lo = ymin.ceil() as i32;
        let hi = ymax.floor() as i32;
        let step = ((hi - lo) / 5).max(1);
        let mut exp = lo;
        while exp <= hi {
            let yv = exp as f64;
            let gy = py0 + ph - (yv - ymin) / (ymax - ymin) * ph;
            let _ = writeln!(
                svg,
                r##"<line x1="{px0:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#e5e7eb" stroke-width="0.9"/>"##,
                px0 + pw
            );
            let _ = writeln!(
                svg,
                r##"<line x1="{:.1}" y1="{gy:.1}" x2="{px0:.1}" y2="{gy:.1}" stroke="#222222" stroke-width="1"/>"##,
                px0 - 4.0
            );
            let _ = writeln!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10.5" fill="#222222">10<tspan baseline-shift="super" font-size="7.5">{exp}</tspan></text>"##,
                px0 - 7.0,
                gy + 3.5
            );
            exp += step;
        }
    } else {
        for i in 0..=5 {
            let frac = i as f64 / 5.0;
            let yv = ymin + frac * (ymax - ymin);
            let gy = py0 + ph - frac * ph;
            let _ = writeln!(
                svg,
                r##"<line x1="{px0:.1}" y1="{gy:.1}" x2="{:.1}" y2="{gy:.1}" stroke="#e5e7eb" stroke-width="0.9"/>"##,
                px0 + pw
            );
            let _ = writeln!(
                svg,
                r##"<line x1="{:.1}" y1="{gy:.1}" x2="{px0:.1}" y2="{gy:.1}" stroke="#222222" stroke-width="1"/>"##,
                px0 - 4.0
            );
            let _ = writeln!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10.5" fill="#222222">{yv:.1}</text>"##,
                px0 - 7.0,
                gy + 3.5
            );
        }
    }

    // Кривые и маркеры
    for s in &panel.series {
        let mut pts = String::new();
        let mut coords = Vec::with_capacity(s.xs.len());
        for (&x, &y) in s.xs.iter().zip(&s.ys) {
            let yv = if panel.log_y { y.max(1e-12).log10() } else { y };
            if !yv.is_finite() {
                continue;
            }
            let sx = px0 + (x - xmin) / (xmax - xmin) * pw;
            let sy = py0 + ph - (yv - ymin) / (ymax - ymin) * ph;
            let _ = write!(pts, "{sx:.1},{sy:.1} ");
            coords.push((sx, sy));
        }
        let dash = if s.dashed { r##" stroke-dasharray="6,4""## } else { "" };
        let _ = writeln!(
            svg,
            r##"<polyline fill="none" stroke="{}" stroke-width="2.1"{dash} points="{pts}"/>"##,
            s.color
        );
        if !matches!(s.marker, Marker::None) {
            for (sx, sy) in coords {
                draw_marker(svg, s.marker, sx, sy, s.color);
            }
        }
    }

    // Повторно рамка поверх линий
    let _ = writeln!(
        svg,
        r##"<rect x="{px0:.1}" y="{py0:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#222222" stroke-width="1"/>"##
    );

    // Заголовок и подписи осей
    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="13" font-weight="600" fill="#111111">{}</text>"##,
        px0 + pw / 2.0,
        oy + 22.0,
        panel.title
    );
    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11.5" fill="#111111">{}</text>"##,
        px0 + pw / 2.0,
        oy + h - 8.0,
        panel.x_label
    );
    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11.5" fill="#111111" transform="rotate(-90 {:.1} {:.1})">{}</text>"##,
        ox + 16.0,
        py0 + ph / 2.0,
        ox + 16.0,
        py0 + ph / 2.0,
        panel.y_label
    );

    // Легенда с позиционированием
    let max_chars = panel
        .series
        .iter()
        .map(|s| s.label.chars().count())
        .max()
        .unwrap_or(10);
    let lw = (46.0 + max_chars as f64 * 5.8).clamp(110.0, 235.0);
    let lh = 16.5 * panel.series.len() as f64 + 10.0;
    let (lx, ly) = match panel.legend {
        LegendPos::TopLeft => (px0 + 9.0, py0 + 9.0),
        LegendPos::TopRight => (px0 + pw - lw - 9.0, py0 + 9.0),
        LegendPos::BottomLeft => (px0 + 9.0, py0 + ph - lh - 9.0),
    };
    let _ = writeln!(
        svg,
        r##"<rect x="{lx:.1}" y="{ly:.1}" width="{lw:.1}" height="{lh:.1}" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#cccccc"/>"##
    );
    for (i, s) in panel.series.iter().enumerate() {
        let y = ly + 15.0 + i as f64 * 16.5;
        let dash = if s.dashed { r##" stroke-dasharray="5,3""## } else { "" };
        let _ = writeln!(
            svg,
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="2"{dash}/>"##,
            lx + 8.0,
            y - 3.5,
            lx + 28.0,
            y - 3.5,
            s.color
        );
        if !matches!(s.marker, Marker::None) {
            draw_marker(svg, s.marker, lx + 18.0, y - 3.5, s.color);
        }
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{y:.1}" font-size="10" fill="#222222">{}</text>"##,
            lx + 34.0,
            s.label
        );
    }
}

fn viridis_hex(t: f64) -> String {
    let t = t.clamp(0.0, 1.0);
    let stops = [
        (68.0, 1.0, 84.0),
        (59.0, 82.0, 139.0),
        (33.0, 145.0, 140.0),
        (94.0, 201.0, 98.0),
        (253.0, 231.0, 37.0),
    ];
    let pos = t * (stops.len() - 1) as f64;
    let i = (pos.floor() as usize).min(stops.len() - 2);
    let f = pos - i as f64;
    let (r0, g0, b0) = stops[i];
    let (r1, g1, b1) = stops[i + 1];
    let r = (r0 + (r1 - r0) * f) as u8;
    let g = (g0 + (g1 - g0) * f) as u8;
    let b = (b0 + (b1 - b0) * f) as u8;
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn render_heatmap_panel(
    svg: &mut String,
    mat: &Mat,
    title: &str,
    x_label: &str,
    y_label: &str,
    ox: f64,
    oy: f64,
    w: f64,
    h: f64,
) {
    let ml = 54.0;
    let mr = 58.0;
    let mt = 34.0;
    let mb = 46.0;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let px0 = ox + ml;
    let py0 = oy + mt;

    let max_v = mat.data.iter().copied().fold(1e-9, f64::max);
    let cw = pw / mat.cols as f64;
    let ch = ph / mat.rows as f64;

    for r in 0..mat.rows {
        for c in 0..mat.cols {
            let color = viridis_hex(mat.get(r, c) / max_v);
            let _ = writeln!(
                svg,
                r##"<rect x="{:.1}" y="{:.1}" width="{:.2}" height="{:.2}" fill="{color}"/>"##,
                px0 + c as f64 * cw,
                py0 + r as f64 * ch,
                cw + 0.3,
                ch + 0.3
            );
        }
    }
    let _ = writeln!(
        svg,
        r##"<rect x="{px0:.1}" y="{py0:.1}" width="{pw:.1}" height="{ph:.1}" fill="none" stroke="#222222" stroke-width="1"/>"##
    );

    // Метки по осям 0, 2, 4, ...
    for idx in (0..mat.cols).step_by(2) {
        let cx = px0 + (idx as f64 + 0.5) * cw;
        let _ = writeln!(
            svg,
            r##"<line x1="{cx:.1}" y1="{:.1}" x2="{cx:.1}" y2="{:.1}" stroke="#222222"/>"##,
            py0 + ph,
            py0 + ph + 4.0
        );
        let _ = writeln!(
            svg,
            r##"<text x="{cx:.1}" y="{:.1}" text-anchor="middle" font-size="10.5" fill="#222222">{idx}</text>"##,
            py0 + ph + 16.0
        );
    }
    for idx in (0..mat.rows).step_by(2) {
        let cy = py0 + (idx as f64 + 0.5) * ch;
        let _ = writeln!(
            svg,
            r##"<line x1="{:.1}" y1="{cy:.1}" x2="{px0:.1}" y2="{cy:.1}" stroke="#222222"/>"##,
            px0 - 4.0
        );
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" text-anchor="end" font-size="10.5" fill="#222222">{idx}</text>"##,
            px0 - 7.0,
            cy + 3.5
        );
    }

    // Цветовая шкала (colorbar)
    let cb_x = px0 + pw + 10.0;
    let cb_w = 13.0;
    let steps = 40;
    let sh = ph / steps as f64;
    for i in 0..steps {
        let t = 1.0 - (i as f64 + 0.5) / steps as f64;
        let color = viridis_hex(t);
        let _ = writeln!(
            svg,
            r##"<rect x="{cb_x:.1}" y="{:.1}" width="{cb_w:.1}" height="{:.2}" fill="{color}"/>"##,
            py0 + i as f64 * sh,
            sh + 0.4
        );
    }
    let _ = writeln!(
        svg,
        r##"<rect x="{cb_x:.1}" y="{py0:.1}" width="{cb_w:.1}" height="{ph:.1}" fill="none" stroke="#222222" stroke-width="0.9"/>"##
    );
    for i in 0..=4 {
        let frac = i as f64 / 4.0;
        let v = max_v * frac;
        let gy = py0 + ph - frac * ph;
        let _ = writeln!(
            svg,
            r##"<text x="{:.1}" y="{:.1}" font-size="9.5" fill="#222222">{v:.2}</text>"##,
            cb_x + cb_w + 4.0,
            gy + 3.0
        );
    }

    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="13" font-weight="600" fill="#111111">{title}</text>"##,
        px0 + pw / 2.0,
        oy + 22.0
    );
    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11.5" fill="#111111">{x_label}</text>"##,
        px0 + pw / 2.0,
        oy + h - 8.0
    );
    let _ = writeln!(
        svg,
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="11.5" fill="#111111" transform="rotate(-90 {:.1} {:.1})">{y_label}</text>"##,
        ox + 16.0,
        py0 + ph / 2.0,
        ox + 16.0,
        py0 + ph / 2.0
    );
}

pub fn save_two_panel_svg(path: &Path, left: &Panel, right: &Panel) {
    let (w, h) = (1040.0, 400.0);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="DejaVu Sans, Segoe UI, Arial, sans-serif">
<rect width="100%" height="100%" fill="#ffffff"/>
"##
    );
    render_line_panel(&mut svg, left, 8.0, 8.0, 508.0, 384.0);
    render_line_panel(&mut svg, right, 524.0, 8.0, 508.0, 384.0);
    svg.push_str("</svg>\n");
    fs::write(path, svg).expect("failed to write svg");
}

pub fn save_transformer_svg(
    path: &Path,
    loss_panel: &Panel,
    value_panel: &Panel,
    attn_last: &Mat,
) {
    let (w, h) = (1380.0, 400.0);
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="DejaVu Sans, Segoe UI, Arial, sans-serif">
<rect width="100%" height="100%" fill="#ffffff"/>
"##
    );
    render_line_panel(&mut svg, loss_panel, 8.0, 8.0, 455.0, 384.0);
    render_line_panel(&mut svg, value_panel, 470.0, 8.0, 455.0, 384.0);
    render_heatmap_panel(
        &mut svg,
        attn_last,
        "Матрица Attention (Soft Hopfield, слой L)",
        "Состояние-ключ s' (Key/Value)",
        "Состояние-запрос s (Query)",
        932.0,
        8.0,
        440.0,
        384.0,
    );
    svg.push_str("</svg>\n");
    fs::write(path, svg).expect("failed to write svg");
}
