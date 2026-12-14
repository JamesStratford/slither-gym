//! A window onto the world, drawn with plain shapes (macroquad, OpenGL).

use std::f32::consts::TAU;
use std::sync::Arc;
use std::time::Instant;

use macroquad::prelude::*;
use tokio::sync::watch;

use crate::shared::{Shared, Steering};
use crate::world::{Phase, Snake, World};

const BACKGROUND: Color = Color::new(0.07, 0.08, 0.11, 1.0);
const GRID: Color = Color::new(1.0, 1.0, 1.0, 0.05);
const BORDER: Color = Color::new(0.85, 0.25, 0.25, 0.9);
const TEXT: Color = Color::new(0.85, 0.88, 0.92, 1.0);
const DIM_TEXT: Color = Color::new(0.55, 0.58, 0.64, 1.0);
const STEER_ARROW: Color = Color::new(0.35, 0.85, 1.0, 0.9);
const BOOST_ARROW: Color = Color::new(1.0, 0.85, 0.2, 0.95);
const GRID_SPACING: f32 = 500.0;
const PALETTE_SIZE: usize = 12;
const MINIMAP_RADIUS: f32 = 70.0;
/// Mouse steering resends only when the heading moves this much (radians) or boost changes.
const STEER_RESOLUTION: f32 = 0.02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Steer towards the mouse; hold the left button or space to boost.
    Mouse,
    /// The policy bridge steers; the window only watches.
    Policy,
}

/// Evenly spaced hues, so snake and food colour indices map to distinct colours.
fn palette_color(index: u8, lightness: f32) -> Color {
    let hue = (usize::from(index) % PALETTE_SIZE) as f32 / PALETTE_SIZE as f32;
    let [red, green, blue] = hsl_to_rgb(hue, 0.65, lightness);
    Color::new(red, green, blue, 1.0)
}

fn hsl_to_rgb(hue: f32, saturation: f32, lightness: f32) -> [f32; 3] {
    let chroma = (1.0 - (2.0 * lightness - 1.0).abs()) * saturation;
    let sector = hue * 6.0;
    let secondary = chroma * (1.0 - (sector % 2.0 - 1.0).abs());
    let (red, green, blue) = match sector as u32 {
        0 => (chroma, secondary, 0.0),
        1 => (secondary, chroma, 0.0),
        2 => (0.0, chroma, secondary),
        3 => (0.0, secondary, chroma),
        4 => (secondary, 0.0, chroma),
        _ => (chroma, 0.0, secondary),
    };
    let offset = lightness - chroma / 2.0;
    [red + offset, green + offset, blue + offset]
}

/// Maps world coordinates to the screen, centred on a world point.
#[derive(Debug, Clone, Copy)]
struct View {
    center: Vec2,
    zoom: f32,
    screen_center: Vec2,
}

impl View {
    fn to_screen(self, x: f32, y: f32) -> Vec2 {
        self.screen_center + (vec2(x, y) - self.center) * self.zoom
    }

    fn world_half_extent(&self) -> Vec2 {
        self.screen_center / self.zoom
    }

    fn is_visible(&self, x: f32, y: f32, margin: f32) -> bool {
        let half = self.world_half_extent() + Vec2::splat(margin);
        (x - self.center.x).abs() <= half.x && (y - self.center.y).abs() <= half.y
    }
}

struct Viewer {
    control: Control,
    steering: watch::Sender<Option<Steering>>,
    zoom_multiplier: f32,
    camera_center: Vec2,
    paused: bool,
}

pub fn window_config() -> Conf {
    Conf {
        window_title: "slither-client".to_owned(),
        window_width: 1280,
        window_height: 800,
        sample_count: 4,
        ..Default::default()
    }
}

pub async fn run(shared: Arc<Shared>, steering: watch::Sender<Option<Steering>>, control: Control) {
    let mut viewer = Viewer { control, steering, zoom_multiplier: 1.0, camera_center: Vec2::ZERO, paused: false };
    loop {
        if is_key_pressed(KeyCode::Escape) {
            viewer.steering.send_replace(None);
            break;
        }
        viewer.handle_view_keys();
        let now = Instant::now();
        clear_background(BACKGROUND);
        {
            let world = shared.world();
            let view = viewer.update_camera(&world, now);
            draw_grid(&view);
            draw_border(&world, &view);
            draw_foods(&world, &view);
            draw_snakes(&world, &view, now);
            viewer.steer_with_mouse(&world);
            viewer.draw_steering(&world, &view, now);
            draw_leaderboard(&world);
            draw_minimap(&world, now);
            viewer.draw_status(&world, &shared, now);
        }
        next_frame().await;
    }
}

impl Viewer {
    fn handle_view_keys(&mut self) {
        let (_, wheel) = mouse_wheel();
        if wheel != 0.0 {
            self.zoom_multiplier = (self.zoom_multiplier * if wheel > 0.0 { 1.1 } else { 1.0 / 1.1 }).clamp(0.05, 8.0);
        }
        if is_key_pressed(KeyCode::P) && self.control == Control::Mouse {
            self.paused = !self.paused;
            if self.paused {
                self.steering.send_replace(None);
            }
        }
    }

    fn update_camera(&mut self, world: &World, now: Instant) -> View {
        let base_zoom = match world.me() {
            Some(me) => {
                let (x, y) = me.head_at(now, world.segment_spacing());
                self.camera_center = vec2(x, y);
                0.9 / (1.0 + (me.scale() - 1.0) * 0.35)
            }
            None => {
                if let Some(constants) = &world.constants {
                    if self.camera_center == Vec2::ZERO {
                        self.camera_center = Vec2::splat(constants.arena_radius);
                    }
                }
                0.5
            }
        };
        View {
            center: self.camera_center,
            zoom: base_zoom * self.zoom_multiplier,
            screen_center: vec2(screen_width(), screen_height()) / 2.0,
        }
    }

    fn steer_with_mouse(&mut self, world: &World) {
        if self.control != Control::Mouse || self.paused || world.me().is_none() || world.phase != Phase::Playing {
            return;
        }
        let offset = Vec2::from(mouse_position()) - vec2(screen_width(), screen_height()) / 2.0;
        let boost = is_mouse_button_down(MouseButton::Left) || is_key_down(KeyCode::Space);
        let previous = *self.steering.borrow();
        let angle = if offset.length_squared() > 16.0 { offset.y.atan2(offset.x) } else { previous.map_or(0.0, |steering| steering.angle) };
        let wanted = Steering { angle, boost };
        let changed = match previous {
            Some(previous) => previous.boost != boost || angle_between(previous.angle, angle) > STEER_RESOLUTION,
            None => true,
        };
        if changed {
            self.steering.send_replace(Some(wanted));
        }
    }

    fn draw_steering(&self, world: &World, view: &View, now: Instant) {
        let (Some(me), Some(steering)) = (world.me(), *self.steering.borrow()) else { return };
        let (x, y) = me.head_at(now, world.segment_spacing());
        let start = view.to_screen(x, y);
        let direction = vec2(steering.angle.cos(), steering.angle.sin());
        let end = start + direction * 120.0;
        let color = if steering.boost { BOOST_ARROW } else { STEER_ARROW };
        draw_line(start.x, start.y, end.x, end.y, 2.0, color);
        let side = vec2(-direction.y, direction.x);
        let left = end - direction * 12.0 + side * 6.0;
        let right = end - direction * 12.0 - side * 6.0;
        draw_triangle(end, left, right, color);
    }

    fn draw_status(&self, world: &World, shared: &Shared, now: Instant) {
        let links = shared.links().clone();
        let mut lines: Vec<(String, Color)> = Vec::new();
        if !links.browser_connected {
            lines.push(("Waiting for the browser relay (userscript/relay.user.js on slither.io)".into(), BOOST_ARROW));
        }
        let phase = match world.phase {
            Phase::Waiting => "waiting for a game",
            Phase::Playing => "playing",
            Phase::Dead => "dead",
        };
        lines.push((format!("game: {phase}"), TEXT));
        if let Some(me) = world.me() {
            let (x, y) = me.head_at(now, world.segment_spacing());
            lines.push((format!("length {}   segments {}   scale {:.2}", world.score_of(me), me.segment_count(), me.scale()), TEXT));
            lines.push((format!("position ({x:.0}, {y:.0})   speed {:.2}", me.speed), DIM_TEXT));
        }
        if world.standings.player_count > 0 {
            lines.push((format!("rank {} of {}", world.standings.rank, world.standings.player_count), TEXT));
        }
        lines.push((format!("{} snakes, {} food in memory", world.snakes.len(), world.foods.len()), DIM_TEXT));
        let control = match (self.control, self.paused) {
            (Control::Mouse, false) => "control: mouse (hold left button or space to boost, P to hand back)".to_owned(),
            (Control::Mouse, true) => "control: handed back to the browser (P to take it)".to_owned(),
            (Control::Policy, _) => match (links.policy_connected, links.policy_round_trip_ms) {
                (true, Some(milliseconds)) => format!("control: policy bridge ({milliseconds:.0} ms round trip)"),
                (true, None) => "control: policy bridge (connected)".to_owned(),
                (false, _) => "control: policy bridge (not connected)".to_owned(),
            },
        };
        lines.push((control, TEXT));
        if world.decode_error_count > 0 {
            let error = world.last_decode_error.as_ref().map(ToString::to_string).unwrap_or_default();
            lines.push((format!("{} decode errors, last: {error}", world.decode_error_count), BORDER));
        }
        lines.push((format!("{} fps   wheel to zoom   esc to quit", get_fps()), DIM_TEXT));
        for (index, (line, color)) in lines.iter().enumerate() {
            draw_text(line, 12.0, 24.0 + index as f32 * 20.0, 20.0, *color);
        }
    }
}

fn angle_between(a: f32, b: f32) -> f32 {
    let difference = (a - b).rem_euclid(TAU);
    difference.min(TAU - difference)
}

fn draw_grid(view: &View) {
    let half = view.world_half_extent();
    let first_x = ((view.center.x - half.x) / GRID_SPACING).floor() as i32;
    let last_x = ((view.center.x + half.x) / GRID_SPACING).ceil() as i32;
    let first_y = ((view.center.y - half.y) / GRID_SPACING).floor() as i32;
    let last_y = ((view.center.y + half.y) / GRID_SPACING).ceil() as i32;
    for column in first_x..=last_x {
        let x = view.to_screen(column as f32 * GRID_SPACING, 0.0).x;
        draw_line(x, 0.0, x, screen_height(), 1.0, GRID);
    }
    for row in first_y..=last_y {
        let y = view.to_screen(0.0, row as f32 * GRID_SPACING).y;
        draw_line(0.0, y, screen_width(), y, 1.0, GRID);
    }
}

fn draw_border(world: &World, view: &View) {
    let Some(constants) = &world.constants else { return };
    let center = view.to_screen(constants.arena_radius, constants.arena_radius);
    let radius = constants.border_radius * view.zoom;
    draw_poly_lines(center.x, center.y, 255, radius, 0.0, 4.0, BORDER);
}

fn draw_foods(world: &World, view: &View) {
    for food in world.foods.values() {
        if !view.is_visible(food.x, food.y, food.radius) {
            continue;
        }
        let position = view.to_screen(food.x, food.y);
        let radius = (food.radius * 0.6 * view.zoom).max(1.5);
        draw_circle(position.x, position.y, radius, palette_color(food.color, 0.68));
    }
}

fn draw_snakes(world: &World, view: &View, now: Instant) {
    let mut snakes: Vec<&Snake> = world.snakes.values().collect();
    // Bigger snakes underneath, ours on top.
    snakes.sort_by(|a, b| {
        let mine = |snake: &Snake| Some(snake.id) == world.my_id;
        mine(a).cmp(&mine(b)).then(b.segment_count().cmp(&a.segment_count()))
    });
    for snake in snakes {
        draw_snake(world, snake, view, now);
    }
}

fn draw_snake(world: &World, snake: &Snake, view: &View, now: Instant) {
    let radius = snake.body_radius();
    let pixel_radius = (radius * view.zoom).max(1.5);
    let body_color = palette_color(snake.color, 0.5);
    let edge_color = palette_color(snake.color, 0.32);
    let (head_x, head_y) = snake.head_at(now, world.segment_spacing());
    let mut previous: Option<Vec2> = None;
    let points = snake.body.iter().map(|point| (point.x, point.y)).chain(std::iter::once((head_x, head_y)));
    for (x, y) in points {
        let position = view.to_screen(x, y);
        let visible = view.is_visible(x, y, radius + world.segment_spacing());
        if let (Some(from), true) = (previous, visible) {
            draw_line(from.x, from.y, position.x, position.y, pixel_radius * 2.0, edge_color);
            draw_line(from.x, from.y, position.x, position.y, pixel_radius * 1.6, body_color);
        }
        if visible {
            draw_circle(position.x, position.y, pixel_radius * 0.8, body_color);
        }
        previous = Some(position);
    }
    let head = view.to_screen(head_x, head_y);
    draw_circle(head.x, head.y, pixel_radius * 1.05, body_color);
    if Some(snake.id) == world.my_id {
        draw_circle_lines(head.x, head.y, pixel_radius * 1.15, 2.0, WHITE);
    }
    draw_eyes(snake, head, pixel_radius);
    if !snake.name.is_empty() {
        let size = measure_text(&snake.name, None, 16, 1.0);
        draw_text(&snake.name, head.x - size.width / 2.0, head.y + pixel_radius + 18.0, 16.0, DIM_TEXT);
    }
}

fn draw_eyes(snake: &Snake, head: Vec2, pixel_radius: f32) {
    let forward = vec2(snake.angle.cos(), snake.angle.sin());
    let side = vec2(-forward.y, forward.x);
    let look = vec2(snake.wanted_angle.cos(), snake.wanted_angle.sin());
    for sign in [-1.0, 1.0] {
        let eye = head + forward * pixel_radius * 0.35 + side * sign * pixel_radius * 0.45;
        draw_circle(eye.x, eye.y, pixel_radius * 0.3, WHITE);
        let pupil = eye + look * pixel_radius * 0.12;
        draw_circle(pupil.x, pupil.y, pixel_radius * 0.15, BLACK);
    }
}

fn draw_leaderboard(world: &World) {
    let x = screen_width() - 240.0;
    for (index, entry) in world.standings.entries.iter().enumerate().take(10) {
        let mine = index + 1 == usize::from(world.standings.my_position);
        let name = if entry.name.is_empty() { "(unnamed)" } else { &entry.name };
        let color = if mine { WHITE } else { palette_color(entry.color, 0.7) };
        let y = 24.0 + index as f32 * 20.0;
        draw_text(format!("#{:<2} {}", index + 1, name), x, y, 18.0, color);
        draw_text(world.leaderboard_score(entry).to_string(), x + 180.0, y, 18.0, color);
    }
}

fn draw_minimap(world: &World, now: Instant) {
    let Some(constants) = &world.constants else { return };
    let center = vec2(screen_width() - MINIMAP_RADIUS - 16.0, screen_height() - MINIMAP_RADIUS - 16.0);
    draw_circle(center.x, center.y, MINIMAP_RADIUS, Color::new(1.0, 1.0, 1.0, 0.06));
    draw_circle_lines(center.x, center.y, MINIMAP_RADIUS, 1.5, DIM_TEXT);
    let Some(me) = world.me() else { return };
    let (x, y) = me.head_at(now, world.segment_spacing());
    let scale = MINIMAP_RADIUS / constants.border_radius;
    let dot = center + (vec2(x, y) - Vec2::splat(constants.arena_radius)) * scale;
    draw_circle(dot.x, dot.y, 3.0, WHITE);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_colors_stay_in_range() {
        for index in 0..=255u8 {
            let color = palette_color(index, 0.5);
            for channel in [color.r, color.g, color.b] {
                assert!((0.0..=1.0).contains(&channel), "index {index}: {color:?}");
            }
        }
    }

    #[test]
    fn angle_between_wraps_around() {
        assert!((angle_between(0.05, TAU - 0.05) - 0.1).abs() < 1e-5);
    }
}
