use super::DecodeError;

/// Big-endian cursor over one packet's payload (the bytes after the command byte).
pub struct PacketReader<'a> {
    bytes: &'a [u8],
    position: usize,
    command: u8,
}

impl<'a> PacketReader<'a> {
    pub fn new(command: u8, bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0, command }
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }

    pub fn has_more(&self) -> bool {
        self.remaining() > 0
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], DecodeError> {
        if self.remaining() < count {
            return Err(DecodeError::Truncated { command: self.command as char });
        }
        let slice = &self.bytes[self.position..self.position + count];
        self.position += count;
        Ok(slice)
    }

    pub fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16, DecodeError> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    pub fn u24(&mut self) -> Result<u32, DecodeError> {
        let bytes = self.take(3)?;
        Ok(u32::from_be_bytes([0, bytes[0], bytes[1], bytes[2]]))
    }

    /// A length-prefixed (one byte) Latin-1 string.
    pub fn short_string(&mut self) -> Result<String, DecodeError> {
        let length = self.u8()? as usize;
        Ok(latin1(self.take(length)?))
    }

    pub fn skip_short_bytes(&mut self) -> Result<(), DecodeError> {
        let length = self.u8()? as usize;
        self.take(length)?;
        Ok(())
    }
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| byte as char).collect()
}
