//! PNG reading and writing, for looking at pictures and handing them to
//! other tools. PNG stores whole numbers, so writing rounds;
//! the exact floats live in the `.npy` file beside each PNG.

use crate::bail;
use crate::error::{Error, Result};
use crate::image::{Image, Transfer, MAX_SIDE};
use std::path::Path;

/// The whole number a sample becomes in a file of `bits` bits:
/// clamp to [0, 1], scale by 2^bits - 1, round half up.
pub fn quantize_sample(v: f32, bits: u8) -> u16 {
    let max = f64::from((1u32 << bits) - 1);
    (f64::from(v).clamp(0.0, 1.0) * max + 0.5).floor() as u16
}

/// PNG bytes for a picture, 8 or 16 bits per sample.
pub fn encode(img: &Image, bits: u8) -> Result<Vec<u8>> {
    let depth = match bits {
        8 => png::BitDepth::Eight,
        16 => png::BitDepth::Sixteen,
        _ => bail!("PNG output is 8 or 16 bits per sample, not {bits}"),
    };
    let color = match img.channels {
        1 => png::ColorType::Grayscale,
        3 => png::ColorType::Rgb,
        n => bail!("PNG output needs 1 or 3 channels, the picture has {n}"),
    };
    let mut raw = Vec::with_capacity(img.data.len() * usize::from(bits / 8));
    for &v in &img.data {
        let q = quantize_sample(v, bits);
        if bits == 8 {
            raw.push(q as u8);
        } else {
            raw.extend_from_slice(&q.to_be_bytes());
        }
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, img.width as u32, img.height as u32);
        encoder.set_color(color);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().map_err(png_error)?;
        writer.write_image_data(&raw).map_err(png_error)?;
        writer.finish().map_err(png_error)?;
    }
    Ok(out)
}

/// A picture from PNG bytes. Values become whole number / (2^bits - 1); an
/// alpha channel is dropped. PNG files are sRGB-encoded unless the caller knows otherwise.
pub fn decode(bytes: &[u8], transfer: Transfer) -> Result<Image> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // Palettes and 1, 2 or 4-bit samples become plain 8-bit samples.
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(png_error)?;
    // The buffer below is sized from the header alone, and a header can claim anything.
    let (width, height) = (reader.info().width as usize, reader.info().height as usize);
    if width > MAX_SIDE || height > MAX_SIDE {
        bail!("PNG is {width} x {height}; at most {MAX_SIDE} pixels a side can be loaded");
    }
    let Some(size) = reader.output_buffer_size() else {
        bail!("PNG is too large to load");
    };
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(png_error)?;
    let (stored, channels) = match info.color_type {
        png::ColorType::Grayscale => (1, 1),
        png::ColorType::GrayscaleAlpha => (2, 1),
        png::ColorType::Rgb => (3, 3),
        png::ColorType::Rgba => (4, 3),
        png::ColorType::Indexed => bail!("PNG palette was not expanded"),
    };
    let (bytes_per, max) = match info.bit_depth {
        png::BitDepth::Eight => (1, 255.0),
        png::BitDepth::Sixteen => (2, 65535.0),
        other => bail!("PNG samples of {other:?} bits were not expanded"),
    };
    let (width, height) = (info.width as usize, info.height as usize);
    let mut img = Image::new(width, height, channels, transfer);
    let pixel_bytes = stored * bytes_per;
    for (i, pixel) in buf[..width * height * pixel_bytes]
        .chunks_exact(pixel_bytes)
        .enumerate()
    {
        for c in 0..channels {
            let b = &pixel[c * bytes_per..];
            let q = if bytes_per == 1 {
                u16::from(b[0])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            };
            img.data[i * channels + c] = (f64::from(q) / max) as f32;
        }
    }
    Ok(img)
}

pub fn write(path: &Path, img: &Image, bits: u8) -> Result<()> {
    std::fs::write(path, encode(img, bits)?)?;
    Ok(())
}

pub fn read(path: &Path, transfer: Transfer) -> Result<Image> {
    let bytes = std::fs::read(path).map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    decode(&bytes, transfer).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

fn png_error(e: impl std::fmt::Display) -> Error {
    Error::new(format!("PNG: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG chunk: length, name, data and the CRC-32 of name and data.
    fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut crc = 0xffff_ffffu32;
        for &byte in kind.iter().chain(data) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
            }
        }
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(data);
        out.extend((!crc).to_be_bytes());
        out
    }

    // A 60-byte file may claim two million billion pixels; the buffer for them must not be asked for.
    #[test]
    fn a_header_that_claims_a_huge_picture_is_an_error() {
        let mut header = Vec::new();
        header.extend(1_000_000u32.to_be_bytes());
        header.extend(2_000_000_000u32.to_be_bytes());
        // 8 bits, grey, and the only compression, filter and interlace settings there are.
        header.extend([8, 0, 0, 0, 0]);
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend(chunk(b"IHDR", &header));
        bytes.extend(chunk(b"IDAT", &[0x78, 0x9c, 0x03, 0, 0, 0, 0, 0x01]));
        bytes.extend(chunk(b"IEND", &[]));
        let message = decode(&bytes, Transfer::Srgb).unwrap_err().0;
        assert!(message.contains("16384"), "{message}");
    }

    #[test]
    fn rounding_is_half_up_and_clamped() {
        assert_eq!(quantize_sample(0.0, 8), 0);
        assert_eq!(quantize_sample(1.0, 8), 255);
        assert_eq!(quantize_sample(-0.3, 8), 0);
        assert_eq!(quantize_sample(1.7, 8), 255);
        // 0.5 / 255 is the boundary between 0 and 1; just under stays 0.
        assert_eq!(quantize_sample(0.001_96, 8), 0);
        assert_eq!(quantize_sample(0.001_97, 8), 1);
        assert_eq!(quantize_sample(1.0, 16), 65535);
        assert_eq!(quantize_sample(0.5, 16), 32768);
    }

    #[test]
    fn every_8_bit_level_round_trips() {
        let img = Image::from_fn(256, 1, 1, Transfer::Srgb, |x, _, _| x as f32 / 255.0);
        let back = decode(&encode(&img, 8).unwrap(), Transfer::Srgb).unwrap();
        assert_eq!(back, img);
    }

    #[test]
    fn sixteen_bit_colour_round_trips() {
        let img = Image::from_fn(7, 5, 3, Transfer::Srgb, |x, y, c| {
            ((x * 9000 + y * 1234 + c * 77) % 65536) as f32 / 65535.0
        });
        let back = decode(&encode(&img, 16).unwrap(), Transfer::Srgb).unwrap();
        assert_eq!((back.width, back.height, back.channels), (7, 5, 3));
        for (a, b) in img.data.iter().zip(&back.data) {
            assert_eq!(quantize_sample(*a, 16), quantize_sample(*b, 16));
        }
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        assert!(decode(b"not a png", Transfer::Srgb).is_err());
        let img = Image::new(2, 2, 1, Transfer::Srgb);
        assert!(encode(&img, 12).is_err());
    }
}
