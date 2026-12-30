//! A draw distance, as games keep one for a large map: the still entities are children of one entity a square cell
//! of the ground (`Look::cell_size` on a side), and a cell farther than `Look::draw_distance` from every camera is
//! hidden whole. Its children are then skipped by Bevy's visibility, extraction and the lod levels, so the work a
//! frame follows what is near the cameras, not the size of the map.

use bevy::prelude::*;
use std::collections::HashMap;

struct Cell {
    parent: Entity,
    /// What its children cover, x and y.
    low: glam::Vec2,
    high: glam::Vec2,
    shown: bool,
}

pub(crate) struct Cells {
    size: f32,
    distance: f32,
    keys: HashMap<(i32, i32), usize>,
    cells: Vec<Cell>,
    /// The eyes it last judged from: it judges again once one has moved a quarter of a cell (or one comes or goes).
    judged: Vec<glam::Vec3>,
}

impl Cells {
    pub fn new(size: f32, distance: f32) -> Cells {
        Cells { size: size.max(1.0), distance, keys: HashMap::new(), cells: Vec::new(), judged: Vec::new() }
    }

    /// Puts `entity` (a still mesh, its bounding sphere `center`, `radius`) under its cell, made on first use.
    /// The cell's index.
    pub fn add(&mut self, world: &mut World, entity: Entity, center: glam::Vec3, radius: f32) -> usize {
        let index = self.cell_of(world, center);
        let cell = &mut self.cells[index];
        cell.low = cell.low.min(center.truncate() - radius);
        cell.high = cell.high.max(center.truncate() + radius);
        if let Ok(mut e) = world.get_entity_mut(entity) {
            e.insert(ChildOf(cell.parent));
        }
        index
    }

    /// The cell `point` is in, made on first use.
    pub fn cell_of(&mut self, world: &mut World, point: glam::Vec3) -> usize {
        let key = ((point.x / self.size).floor() as i32, (point.y / self.size).floor() as i32);
        if let Some(&index) = self.keys.get(&key) {
            return index;
        }
        let parent = world.spawn((Transform::IDENTITY, Visibility::Inherited)).id();
        self.cells.push(Cell { parent, low: point.truncate(), high: point.truncate(), shown: true });
        self.keys.insert(key, self.cells.len() - 1);
        self.cells.len() - 1
    }

    pub fn shown(&self, cell: usize) -> bool {
        self.cells.get(cell).is_none_or(|c| c.shown)
    }

    /// Hides the cells farther than the draw distance from every eye and shows the rest. Whether any changed.
    pub fn update(&mut self, world: &mut World, eyes: &[glam::Vec3]) -> bool {
        let moved = eyes.len() != self.judged.len() || eyes.iter().zip(&self.judged).any(|(a, b)| a.distance(*b) > self.size / 4.0);
        if !moved || eyes.is_empty() {
            return false;
        }
        self.judged = eyes.to_vec();
        let mut changed = false;
        for cell in &mut self.cells {
            let near = eyes.iter().map(|e| e.truncate().clamp(cell.low, cell.high).distance(e.truncate())).fold(f32::INFINITY, f32::min);
            let shown = near <= self.distance;
            if shown != cell.shown {
                cell.shown = shown;
                changed = true;
                if let Ok(mut e) = world.get_entity_mut(cell.parent) {
                    e.insert(if shown { Visibility::Inherited } else { Visibility::Hidden });
                }
            }
        }
        changed
    }
}
