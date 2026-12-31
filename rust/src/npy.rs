//! Native NumPy `.npy` reader/writer and `.npz` (ZIP) archive reader.
//! Zero `unsafe` code; supports `<f4`, `<f8`, `<i4`, `<i8`, `<u1`, `|u1`, `|b1`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::Pod;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Parsed NumPy array payload.
#[derive(Clone, Debug)]
pub struct NpyArray {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn into_f32(self) -> Result<(Vec<usize>, Vec<f32>)> {
        let shape = self.shape;
        match self.descr.as_str() {
            "<f4" | "=f4" => Ok((shape, bytes_to_vec::<f32>(&self.data)?)),
            "<f8" | "=f8" => {
                let vals = bytes_to_vec::<f64>(&self.data)?;
                Ok((shape, vals.into_iter().map(|v| v as f32).collect()))
            }
            other => bail!("Cannot convert NPY dtype '{other}' to f32"),
        }
    }

    pub fn into_f64(self) -> Result<(Vec<usize>, Vec<f64>)> {
        let shape = self.shape;
        match self.descr.as_str() {
            "<f8" | "=f8" => Ok((shape, bytes_to_vec::<f64>(&self.data)?)),
            "<f4" | "=f4" => {
                let vals = bytes_to_vec::<f32>(&self.data)?;
                Ok((shape, vals.into_iter().map(|v| v as f64).collect()))
            }
            other => bail!("Cannot convert NPY dtype '{other}' to f64"),
        }
    }

    pub fn into_i32(self) -> Result<(Vec<usize>, Vec<i32>)> {
        let shape = self.shape;
        match self.descr.as_str() {
            "<i4" | "=i4" => Ok((shape, bytes_to_vec::<i32>(&self.data)?)),
            "<i8" | "=i8" => {
                let vals = bytes_to_vec::<i64>(&self.data)?;
                Ok((shape, vals.into_iter().map(|v| v as i32).collect()))
            }
            "<u4" | "=u4" => {
                let vals = bytes_to_vec::<u32>(&self.data)?;
                Ok((shape, vals.into_iter().map(|v| v as i32).collect()))
            }
            other => bail!("Cannot convert NPY dtype '{other}' to i32"),
        }
    }

    pub fn into_i64(self) -> Result<(Vec<usize>, Vec<i64>)> {
        let shape = self.shape;
        match self.descr.as_str() {
            "<i8" | "=i8" => Ok((shape, bytes_to_vec::<i64>(&self.data)?)),
            "<i4" | "=i4" => {
                let vals = bytes_to_vec::<i32>(&self.data)?;
                Ok((shape, vals.into_iter().map(|v| v as i64).collect()))
            }
            other => bail!("Cannot convert NPY dtype '{other}' to i64"),
        }
    }

    pub fn into_u8(self) -> Result<(Vec<usize>, Vec<u8>)> {
        let shape = self.shape;
        match self.descr.as_str() {
            "|u1" | "|b1" | "<u1" => Ok((shape, self.data)),
            other => bail!("Cannot convert NPY dtype '{other}' to u8"),
        }
    }
}

fn bytes_to_vec<T: Pod>(raw: &[u8]) -> Result<Vec<T>> {
    let elem = std::mem::size_of::<T>();
    if !raw.len().is_multiple_of(elem) {
        bail!("Byte buffer length {} is not a multiple of {elem}", raw.len());
    }
    let count = raw.len() / elem;
    let mut out = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(raw);
    Ok(out)
}

/// Parse a `.npy` byte stream.
pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        bail!("Invalid NPY magic header");
    }
    let major = bytes[6];
    let _minor = bytes[7];
    let (header_len, header_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("Truncated NPY v2/v3 header");
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        v => bail!("Unsupported NPY format version {v}"),
    };
    let data_start = header_start + header_len;
    if data_start > bytes.len() {
        bail!("NPY header extends past EOF");
    }
    let header_str = std::str::from_utf8(&bytes[header_start..data_start])
        .context("NPY header is not valid UTF-8")?;

    let descr = parse_py_string_field(header_str, "'descr'")
        .or_else(|| parse_py_string_field(header_str, "\"descr\""))
        .ok_or_else(|| anyhow!("Missing 'descr' in NPY header: {header_str}"))?;

    let fortran = header_str.contains("'fortran_order': True")
        || header_str.contains("\"fortran_order\": True");
    if fortran {
        bail!("Fortran-ordered NPY arrays are not supported: {header_str}");
    }

    let shape = parse_py_shape(header_str)
        .ok_or_else(|| anyhow!("Missing 'shape' in NPY header: {header_str}"))?;

    let elem_size = descr_elem_size(&descr)?;
    let expected_bytes = shape
        .iter()
        .try_fold(elem_size, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("NPY shape overflow: {shape:?}"))?;
    let payload = &bytes[data_start..];
    if payload.len() < expected_bytes {
        bail!(
            "Truncated NPY payload: expected {expected_bytes} bytes, got {}",
            payload.len()
        );
    }

    Ok(NpyArray {
        descr,
        shape,
        data: payload[..expected_bytes].to_vec(),
    })
}

fn parse_py_string_field(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let rest = &header[idx + key.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let quote = after.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let inner = &after[1..];
    let end = inner.find(quote)?;
    Some(inner[..end].to_string())
}

fn parse_py_shape(header: &str) -> Option<Vec<usize>> {
    let idx = header.find("'shape'").or_else(|| header.find("\"shape\""))?;
    let rest = &header[idx..];
    let open = rest.find('(')?;
    let close = rest[open..].find(')')?;
    let tuple = rest[open + 1..open + close].trim();
    if tuple.is_empty() {
        return Some(vec![]);
    }
    let mut dims = Vec::new();
    for part in tuple.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        dims.push(p.parse::<usize>().ok()?);
    }
    Some(dims)
}

fn descr_elem_size(descr: &str) -> Result<usize> {
    let digits: String = descr.chars().skip_while(|c| !c.is_ascii_digit()).collect();
    let n: usize = digits
        .parse()
        .with_context(|| format!("Unsupported NPY dtype '{descr}'"))?;
    Ok(n)
}

/// Read a single `.npy` file from disk.
pub fn read_npy(path: &Path) -> Result<NpyArray> {
    let bytes =
        std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    parse_npy(&bytes).with_context(|| format!("Failed to parse {}", path.display()))
}

/// Read all `.npy` arrays from a `.npz` (ZIP) archive.
pub fn read_npz(path: &Path) -> Result<HashMap<String, NpyArray>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(BufReader::new(file))
        .with_context(|| format!("Failed to open NPZ archive {}", path.display()))?;
    let mut map = HashMap::with_capacity(archive.len());
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let raw_name = entry.name().to_string();
        if !raw_name.ends_with(".npy") {
            continue;
        }
        let key = raw_name.trim_end_matches(".npy").to_string();
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut buf)?;
        let arr = parse_npy(&buf)
            .with_context(|| format!("Failed to parse member '{raw_name}' in {}", path.display()))?;
        map.insert(key, arr);
    }
    Ok(map)
}

fn build_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let inner: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", inner.join(", "))
        }
    };
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    // Align total header (10 + header_len) to a multiple of 64 bytes per NPY spec.
    let preamble = 10usize;
    let raw_len = dict.len() + 1; // +1 for trailing '\n'
    let padded_total = (preamble + raw_len).div_ceil(64) * 64;
    let header_len = padded_total - preamble;
    let pad_spaces = header_len - raw_len;

    let mut out = Vec::with_capacity(padded_total);
    out.extend_from_slice(NPY_MAGIC);
    out.push(1u8); // major
    out.push(0u8); // minor
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.resize(out.len() + pad_spaces, b' ');
    out.push(b'\n');
    out
}

/// Write a slice of `Pod` values to a NumPy `.npy` v1.0 file.
pub fn write_npy<T: Pod>(path: &Path, descr: &str, shape: &[usize], data: &[T]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if data.len() != expected {
        bail!(
            "write_npy shape {shape:?} expects {expected} elements, got {}",
            data.len()
        );
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file =
        File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
    let header = build_npy_header(descr, shape);
    file.write_all(&header)?;
    file.write_all(bytemuck::cast_slice(data))?;
    file.flush()?;
    Ok(())
}

/// Streaming `.npy` writer for writing rollout frames incrementally without holding
/// the entire 405-frame trajectory in RAM simultaneously.
pub struct StreamingNpyWriter {
    file: File,
}

impl StreamingNpyWriter {
    pub fn create(path: &Path, descr: &str, shape: &[usize]) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let elem_size = descr_elem_size(descr)?;
        let data_bytes = shape
            .iter()
            .try_fold(elem_size, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| anyhow!("StreamingNpyWriter shape overflow: {shape:?}"))?;
        let header = build_npy_header(descr, shape);
        let total_bytes = (header.len() as u64)
            .checked_add(data_bytes as u64)
            .ok_or_else(|| anyhow!("StreamingNpyWriter file size overflow"))?;

        let mut file =
            File::create(path).with_context(|| format!("Failed to create {}", path.display()))?;
        // Preallocate final size so partially written rollouts remain valid, loadable NPY files.
        file.set_len(total_bytes)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header)?;
        Ok(Self { file })
    }

    pub fn write_frame<T: Pod>(&mut self, frame: &[T]) -> Result<()> {
        self.file.write_all(bytemuck::cast_slice(frame))?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.file.flush()?;
        Ok(())
    }
}
