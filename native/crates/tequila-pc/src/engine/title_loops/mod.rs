//! The title's own walks, with the same results in less time.
//!
//! A profile of the city names places in the engine's update that wait for memory or for one worker to finish a walk while others wait. Those here do what
//! the title does, bit for bit and in its order, with helpers from the same wave or with the next node's memory asked for ahead. Each stands alone: its
//! place in the title is compared before anything is changed, those that need AVX2 or FMA are left out on a processor without, and one that does not fit is
//! said in the log and leaves the title's own.
//!
//! `LARP_PC_COLLISION_WALK=0`: one worker walks the collision trees and the tick sleeps meanwhile ([`collision_walk`]).
//!
//! `LARP_PC_ANIMATION_WALK=0`: the walk of the animation tree is the title's ([`animation_walk`]).
//!
//! `LARP_PC_READ_AHEAD=0`: nothing is asked for ahead of the title's own loops ([`read_ahead`]).
mod animation_walk;
mod collision_walk;
mod image;
mod read_ahead;
#[cfg(test)]
mod tests;

use super::title_code::guard;

const COLLISION: &str = "LARP_PC_COLLISION_WALK";
const ANIMATION: &str = "LARP_PC_ANIMATION_WALK";
const AHEAD: &str = "LARP_PC_READ_AHEAD";

/// The switch, what it is, and what puts it in.
type Part = (
    &'static str,
    &'static str,
    unsafe fn(usize) -> Result<(), String>,
);

fn parts() -> [Part; 5] {
    [
        (
            AHEAD,
            "jobs of the graph, asked for ahead",
            read_ahead::install_graph,
        ),
        (AHEAD, "poses, asked for ahead", read_ahead::install_pose),
        (
            AHEAD,
            "owners of moved memory, asked for ahead",
            read_ahead::install_heap,
        ),
        (
            ANIMATION,
            "walk of the animation tree",
            animation_walk::install,
        ),
        (
            COLLISION,
            "walk of the collision trees",
            collision_walk::install,
        ),
    ]
}

/// Once the scheduler's functions that others compare are changed.
///
/// # Safety
/// See [`super::finish`].
pub(super) unsafe fn install_last(build: &str, base: usize) {
    if build != super::image::BUILD {
        return;
    }
    image::mapped(base);
    for (switch, what, place) in parts() {
        // SAFETY: the callers'; each compares its code before it changes any.
        guard(switch, what, "the title's own stays", || unsafe {
            place(base)
        });
    }
}
