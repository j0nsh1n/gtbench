//! Ground truth of one frame of a sequence (SPEC.md section 4.5): per pixel,
//! where it came from, whether that history is usable, and how old it is.

use crate::bail;
use crate::error::Result;
use crate::npy::{Npy, NpyData};

/// Backward motion vectors in pixels. Adding `get(x, y)` to the centre of
/// pixel (x, y) gives where that point of the scene was one frame earlier.
#[derive(Clone, Debug, PartialEq)]
pub struct Flow {
    pub width: usize,
    pub height: usize,
    /// `(dx, dy)` per pixel, row by row.
    pub data: Vec<f32>,
}

impl Flow {
    pub fn new(width: usize, height: usize) -> Self {
        Flow {
            width,
            height,
            data: vec![0.0; width * height * 2],
        }
    }

    pub fn get(&self, x: usize, y: usize) -> (f32, f32) {
        let i = (y * self.width + x) * 2;
        (self.data[i], self.data[i + 1])
    }

    pub fn set(&mut self, x: usize, y: usize, dx: f32, dy: f32) {
        let i = (y * self.width + x) * 2;
        self.data[i] = dx;
        self.data[i + 1] = dy;
    }

    /// The array of shape (height, width, 2) that manifests point to.
    pub fn to_npy(&self) -> Npy {
        Npy::f32(vec![self.height, self.width, 2], self.data.clone())
    }

    pub fn from_npy(npy: Npy) -> Result<Flow> {
        let [height, width, 2] = npy.shape[..] else {
            bail!(
                "motion vectors need shape (height, width, 2), the array has {:?}",
                npy.shape
            );
        };
        let NpyData::F32(data) = npy.data else {
            bail!("motion vectors need 32-bit float samples (<f4)");
        };
        Ok(Flow {
            width,
            height,
            data,
        })
    }
}

/// Status values of SPEC 4.5.
pub mod status {
    /// The point was visible one frame earlier: its history can be used.
    pub const VALID: u8 = 0;
    /// The point was hidden behind another layer one frame earlier.
    pub const DISOCCLUDED: u8 = 1;
    /// The point was outside the frame one frame earlier.
    pub const ENTERED: u8 = 2;
    /// First frame of the sequence: nothing has a history.
    pub const FIRST_FRAME: u8 = 3;
}

/// Everything known about one frame, at unjittered pixel centres.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameTruth {
    pub flow: Flow,
    /// One of the [`status`] values per pixel.
    pub status: Vec<u8>,
    /// Consecutive earlier frames in which the point was visible, capped at 255.
    pub age: Vec<u8>,
    /// Index of the layer in front.
    pub layer: Vec<u8>,
}

impl FrameTruth {
    /// The truth of a first frame: no motion, no history.
    pub fn first_frame(width: usize, height: usize) -> Self {
        FrameTruth {
            flow: Flow::new(width, height),
            status: vec![status::FIRST_FRAME; width * height],
            age: vec![0; width * height],
            layer: vec![0; width * height],
        }
    }

    pub fn width(&self) -> usize {
        self.flow.width
    }

    pub fn height(&self) -> usize {
        self.flow.height
    }

    /// A per-pixel byte map as the array of shape (height, width) that manifests point to.
    pub fn bytes_npy(&self, map: &[u8]) -> Npy {
        Npy::u8(vec![self.height(), self.width()], map.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_round_trips_through_npy_in_dx_dy_order() {
        let mut flow = Flow::new(3, 2);
        flow.set(2, 1, -1.5, 0.25);
        let npy = flow.to_npy();
        assert_eq!(npy.shape, vec![2, 3, 2]);
        // Pixel (2, 1) is the last one: its dx and dy are the last two samples.
        let NpyData::F32(ref data) = npy.data else {
            panic!("float data expected")
        };
        assert_eq!(&data[10..], &[-1.5, 0.25]);
        assert_eq!(Flow::from_npy(npy).unwrap(), flow);
    }

    #[test]
    fn flow_refuses_other_shapes_and_types() {
        assert!(Flow::from_npy(Npy::f32(vec![2, 3, 3], vec![0.0; 18])).is_err());
        assert!(Flow::from_npy(Npy::u8(vec![1, 1, 2], vec![0, 0])).is_err());
    }

    #[test]
    fn first_frame_has_no_history() {
        let truth = FrameTruth::first_frame(4, 3);
        assert_eq!((truth.width(), truth.height()), (4, 3));
        assert!(truth.status.iter().all(|&s| s == status::FIRST_FRAME));
        assert!(truth.age.iter().all(|&a| a == 0));
        assert_eq!(truth.bytes_npy(&truth.status).shape, vec![3, 4]);
    }
}
