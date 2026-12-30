//! NumPy `.npy` files (format version 1.0): the exact, lossless container for
//! pictures, motion vectors and masks. `numpy.load` reads them directly.

use crate::bail;
use crate::error::Result;
use crate::image::{Image, Transfer};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// An array in C order (last index fastest).
#[derive(Clone, Debug, PartialEq)]
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl NpyData {
    fn descr(&self) -> &'static str {
        match self {
            NpyData::F32(_) => "<f4",
            NpyData::U8(_) => "|u1",
            NpyData::U16(_) => "<u2",
        }
    }

    fn len(&self) -> usize {
        match self {
            NpyData::F32(v) => v.len(),
            NpyData::U8(v) => v.len(),
            NpyData::U16(v) => v.len(),
        }
    }
}

const MAGIC: &[u8] = b"\x93NUMPY\x01\x00";

impl Npy {
    pub fn f32(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Npy {
            shape,
            data: NpyData::F32(data),
        }
    }

    pub fn u8(shape: Vec<usize>, data: Vec<u8>) -> Self {
        Npy {
            shape,
            data: NpyData::U8(data),
        }
    }

    /// A picture as an array of shape (height, width, channels).
    pub fn from_image(img: &Image) -> Self {
        Npy::f32(vec![img.height, img.width, img.channels], img.data.clone())
    }

    /// A picture from an array of shape (height, width, channels) or (height, width).
    /// The file does not say how its values relate to light, so the caller does.
    pub fn into_image(self, transfer: Transfer) -> Result<Image> {
        let (height, width, channels) = match self.shape[..] {
            [h, w] => (h, w, 1),
            [h, w, c] => (h, w, c),
            _ => bail!(
                "a picture needs 2 or 3 dimensions, the array has shape {:?}",
                self.shape
            ),
        };
        if channels != 1 && channels != 3 {
            bail!("a picture needs 1 or 3 channels, the array has {channels}");
        }
        let NpyData::F32(data) = self.data else {
            bail!("a picture needs 32-bit float samples (<f4)");
        };
        Ok(Image {
            width,
            height,
            channels,
            transfer,
            data,
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let count: usize = self.shape.iter().product();
        assert_eq!(
            count,
            self.data.len(),
            "shape {:?} does not match the data",
            self.shape
        );
        // numpy's own spelling: "(3,)" for one dimension, "(1, 2, 3)" for more.
        let mut dims = self
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        if self.shape.len() == 1 {
            dims.push(',');
        }
        let mut header = format!(
            "{{'descr': '{}', 'fortran_order': False, 'shape': ({dims}), }}",
            self.data.descr()
        );
        // numpy pads with spaces so that the data starts at a multiple of 64 bytes.
        let unpadded = MAGIC.len() + 2 + header.len() + 1;
        header.push_str(&" ".repeat((64 - unpadded % 64) % 64));
        header.push('\n');
        let mut out = Vec::with_capacity(MAGIC.len() + 2 + header.len() + count * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        match &self.data {
            NpyData::F32(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            NpyData::U8(v) => out.extend_from_slice(v),
            NpyData::U16(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Npy> {
        if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
            bail!("not a .npy file");
        }
        if bytes[6] != 1 {
            bail!(
                "only .npy format version 1 is supported, this file is version {}",
                bytes[6]
            );
        }
        let header_len = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        let Some(header) = bytes.get(10..10 + header_len) else {
            bail!(".npy header is cut short");
        };
        let header = std::str::from_utf8(header)
            .map_err(|_| crate::error::Error::new(".npy header is not text"))?;
        if !header.contains("'fortran_order': False") {
            bail!(".npy file must be in C order ('fortran_order': False)");
        }
        let descr = between(header, "'descr': '", "'")?;
        let shape_text = between(header, "'shape': (", ")")?;
        let mut shape = Vec::new();
        let parts: Vec<&str> = shape_text.split(',').map(str::trim).collect();
        // numpy writes "(3,)" for one dimension and "()" for none, so only the last part may be empty.
        let dims = match parts.split_last() {
            Some((&"", before)) => before,
            _ => &parts[..],
        };
        for part in dims {
            let dim: usize = part.parse().map_err(|_| {
                crate::error::Error::new(format!(".npy shape entry {part:?} is not a number"))
            })?;
            shape.push(dim);
        }
        let Some(count) = shape
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        else {
            bail!(".npy shape {shape:?} holds more samples than a file can");
        };
        let body = &bytes[10 + header_len..];
        let data = match descr {
            "<f4" => NpyData::F32(
                exact(body, count, 4)?
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect(),
            ),
            "|u1" => NpyData::U8(exact(body, count, 1)?.to_vec()),
            "<u2" => NpyData::U16(
                exact(body, count, 2)?
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect(),
            ),
            other => bail!("unsupported .npy sample type {other:?} (supported: <f4, |u1, <u2)"),
        };
        Ok(Npy { shape, data })
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.encode())?;
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Npy> {
        let bytes = std::fs::read(path)
            .map_err(|e| crate::error::Error::new(format!("{}: {e}", path.display())))?;
        Npy::decode(&bytes)
            .map_err(|e| crate::error::Error::new(format!("{}: {e}", path.display())))
    }
}

fn between<'a>(text: &'a str, start: &str, end: &str) -> Result<&'a str> {
    let Some(from) = text.find(start) else {
        bail!(".npy header has no {start:?} entry");
    };
    let rest = &text[from + start.len()..];
    let Some(to) = rest.find(end) else {
        bail!(".npy header entry {start:?} does not end");
    };
    Ok(&rest[..to])
}

fn exact(body: &[u8], count: usize, size: usize) -> Result<&[u8]> {
    if count.checked_mul(size) != Some(body.len()) {
        bail!(
            ".npy data holds {} bytes, the shape needs {count} samples of {size} bytes",
            body.len()
        );
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swap(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        assert_eq!(from.len(), to.len());
        let at = bytes
            .windows(from.len())
            .position(|w| w == from)
            .expect("pattern present");
        let mut out = bytes.to_vec();
        out[at..at + to.len()].copy_from_slice(to);
        out
    }

    // 2^62 * 4 and 2^63 * 2 do not fit in 64 bits, and neither does 2^62 samples of 4 bytes.
    #[test]
    fn a_shape_too_large_to_count_is_an_error_not_a_panic() {
        let good = Npy::f32(vec![1, 2, 3], vec![0.0; 6]).encode();
        for shape in [
            "(4611686018427387904, 4)",
            "(9223372036854775808, 2)",
            "(4611686018427387904,)",
        ] {
            let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
            let mut bytes = good[..8].to_vec();
            bytes.extend((header.len() as u16).to_le_bytes());
            bytes.extend(header.as_bytes());
            bytes.extend(&good[128..]);
            let message = Npy::decode(&bytes).unwrap_err().0;
            assert!(message.contains("shape"), "{shape}: {message}");
        }
    }

    // Dropping the empty entry would read these as (2, 3) and (6,), which fit the 6 samples that follow.
    #[test]
    fn a_shape_with_a_missing_entry_is_refused() {
        let good = Npy::f32(vec![1, 2, 3], vec![0.0; 6]).encode();
        for shape in ["(2,,3)", "(,6)"] {
            let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
            let mut bytes = good[..8].to_vec();
            bytes.extend((header.len() as u16).to_le_bytes());
            bytes.extend(header.as_bytes());
            bytes.extend(&good[128..]);
            let message = Npy::decode(&bytes).unwrap_err().0;
            assert!(message.contains("shape entry"), "{shape}: {message}");
        }
    }

    // The exact bytes numpy 2.4 writes for np.arange(6, dtype='<f4').reshape(1, 2, 3).
    #[test]
    fn header_matches_numpy_byte_for_byte() {
        let npy = Npy::f32(vec![1, 2, 3], (0..6).map(|v| v as f32).collect());
        let bytes = npy.encode();
        let expected_header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2, 3), }";
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 118);
        assert_eq!(
            &bytes[10..10 + expected_header.len()],
            expected_header.as_bytes()
        );
        assert_eq!(bytes[127], b'\n');
        assert_eq!(bytes.len(), 128 + 24);
        assert_eq!(&bytes[128..132], &0.0f32.to_le_bytes());
        assert_eq!(&bytes[148..152], &5.0f32.to_le_bytes());
    }

    #[test]
    fn round_trips_every_sample_type() {
        for npy in [
            Npy::f32(
                vec![2, 2, 2],
                vec![0.0, -1.5, f32::MIN_POSITIVE, 1e30, 0.1, 0.2, 0.3, 0.4],
            ),
            Npy::u8(vec![3], vec![0, 127, 255]),
            Npy {
                shape: vec![2, 1],
                data: NpyData::U16(vec![1, 65535]),
            },
        ] {
            assert_eq!(Npy::decode(&npy.encode()).unwrap(), npy);
        }
    }

    #[test]
    fn one_dimension_keeps_numpy_trailing_comma() {
        let bytes = Npy::u8(vec![3], vec![1, 2, 3]).encode();
        let header = std::str::from_utf8(&bytes[10..]).unwrap();
        assert!(header.contains("'shape': (3,),"), "{header:?}");
    }

    #[test]
    fn picture_round_trip_keeps_shape_and_bits() {
        let img = Image::from_fn(5, 3, 3, Transfer::Linear, |x, y, c| {
            (x * 7 + y * 3 + c) as f32 / 50.0
        });
        let back = Npy::decode(&Npy::from_image(&img).encode())
            .unwrap()
            .into_image(Transfer::Linear)
            .unwrap();
        assert_eq!(back, img);
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        assert!(Npy::decode(b"PNG").is_err());
        let mut bytes = Npy::u8(vec![4], vec![1, 2, 3, 4]).encode();
        bytes.pop();
        assert!(Npy::decode(&bytes).unwrap_err().0.contains("holds 3 bytes"));
        // Same-length byte swaps keep the header length field right.
        let fortran = swap(&Npy::u8(vec![1], vec![1]).encode(), b"False", b"True ");
        assert!(Npy::decode(&fortran).unwrap_err().0.contains("C order"));
        let doubles = swap(&Npy::u8(vec![1], vec![1]).encode(), b"|u1", b"<f8");
        assert!(Npy::decode(&doubles).unwrap_err().0.contains("<f8"));
        let wrong_rank = Npy::f32(vec![2, 2, 2, 1], vec![0.0; 8]);
        assert!(wrong_rank.into_image(Transfer::Linear).is_err());
    }
}
