//! A draw distance, as games keep one for a large map: the still entities are children of one entity a square cell
//! of the ground (`Look::cell_size` on a side), and a cell farther than `Look::draw_distance` from every camera is
//! hidden whole. Its children are then skipped by Bevy's visibility, extraction and the lod levels, so the work a
//! frame follows what is near the cameras, not the size of the map.

use bevy::prelude::*;
use std::collections::HashMap;

struct Cell {
    parent: Entity,
    key: (i32, i32),
    /// What its children cover, x and y.
    low: glam::Vec2,
    high: glam::Vec2,
    shown: bool,
    /// What is put in it or reads it (`add`, `cell_of`) and has not let it go (`release`); none: it is gone.
    users: usize,
}

pub(crate) struct Cells {
    size: f32,
    distance: f32,
    keys: HashMap<(i32, i32), usize>,
    cells: Vec<Cell>,
    /// Cells let go (their parents gone), to take again: an index never moves.
    free: Vec<usize>,
    /// The eyes it last judged from: it judges again once one has moved a quarter of a cell (or one comes or goes).
    judged: Vec<glam::Vec3>,
}

impl Cells {
    pub fn new(size: f32, distance: f32) -> Cells {
        Cells { size: size.max(1.0), distance, keys: HashMap::new(), cells: Vec::new(), free: Vec::new(), judged: Vec::new() }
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

    /// The cell `point` is in, made on first use; one user more of it.
    pub fn cell_of(&mut self, world: &mut World, point: glam::Vec3) -> usize {
        let key = ((point.x / self.size).floor() as i32, (point.y / self.size).floor() as i32);
        if let Some(&index) = self.keys.get(&key) {
            self.cells[index].users += 1;
            return index;
        }
        let parent = world.spawn((Transform::IDENTITY, Visibility::Inherited)).id();
        let cell = Cell { parent, key, low: point.truncate(), high: point.truncate(), shown: true, users: 1 };
        let index = match self.free.pop() {
            Some(index) => {
                self.cells[index] = cell;
                index
            }
            None => {
                self.cells.push(cell);
                self.cells.len() - 1
            }
        };
        self.keys.insert(key, index);
        index
    }

    /// One user fewer of cell `index` (from `add` or `cell_of`): with none left its parent goes (what was put in it
    /// gone already) and its index is taken again.
    pub fn release(&mut self, world: &mut World, index: usize) {
        let Some(cell) = self.cells.get_mut(index).filter(|c| c.users > 0) else { return };
        cell.users -= 1;
        if cell.users > 0 {
            return;
        }
        if let Ok(e) = world.get_entity_mut(cell.parent) {
            e.despawn();
        }
        self.keys.remove(&cell.key);
        self.free.push(index);
    }

    /// The cells with a parent in the world.
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.cells.iter().filter(|c| c.users > 0).count()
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
        for cell in self.cells.iter_mut().filter(|c| c.users > 0) {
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
