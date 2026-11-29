use std::collections::BTreeMap;
use std::io::{self, Read, Write};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
}

#[derive(Debug)]
pub enum ParseError {
    Eof,
    BadRequest(&'static str),
    PayloadTooLarge,
    Io(io::Error),
}

pub fn read_request<R: Read>(reader: &mut R) -> Result<HttpRequest, ParseError> {
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 2048];
    let header_end;

    loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(ParseError::PayloadTooLarge);
        }
        let n = reader.read(&mut tmp).map_err(ParseError::Io)?;
        if n == 0 {
            return if buf.is_empty() {
                Err(ParseError::Eof)
            } else {
                Err(ParseError::BadRequest("truncated HTTP headers"))
            };
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let head = std::str::from_utf8(&buf[..header_end - 4])
        .map_err(|_| ParseError::BadRequest("non-UTF8 headers"))?;
    let mut lines = head.split("\r\n");
    let req_line = lines
        .next()
        .ok_or(ParseError::BadRequest("empty request"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or(ParseError::BadRequest("missing method"))?
        .to_string();
    let target = parts
        .next()
        .ok_or(ParseError::BadRequest("missing target"))?;
    let version = parts
        .next()
        .ok_or(ParseError::BadRequest("missing version"))?;
    if !version.starts_with("HTTP/1.") {
        return Err(ParseError::BadRequest("unsupported HTTP version"));
    }
    let path = target.split('?').next().unwrap_or("/").to_string();

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len = match headers.get("content-length") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| ParseError::BadRequest("invalid Content-Length"))?,
        None => 0,
    };
    if content_len > MAX_BODY_BYTES {
        return Err(ParseError::PayloadTooLarge);
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_len {
        let need = (content_len - body.len()).min(tmp.len());
        let n = reader.read(&mut tmp[..need]).map_err(ParseError::Io)?;
        if n == 0 {
            return Err(ParseError::BadRequest("truncated request body"));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

pub fn write_response<W: Write>(
    w: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    w.write_all(body)?;
    w.flush()
}

pub fn write_sse_headers<W: Write>(w: &mut W) -> io::Result<()> {
    write!(
        w,
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: close\r\n\r\n"
    )?;
    w.flush()
}

pub fn write_sse_data<W: Write>(w: &mut W, json_payload: &str) -> io::Result<()> {
    write!(w, "data: {json_payload}\n\n")?;
    w.flush()
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn http_rejects_oversized_and_truncated() {
        let mut trunc = Cursor::new(b"GET / HTTP/1.1\r\nHost: x\r\n".to_vec());
        assert!(matches!(
            read_request(&mut trunc),
            Err(ParseError::BadRequest(_))
        ));

        let too_big = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let mut cur = Cursor::new(too_big.into_bytes());
        assert!(matches!(
            read_request(&mut cur),
            Err(ParseError::PayloadTooLarge)
        ));
    }

    #[test]
    fn http_parses_query_path_and_body() {
        let raw = b"POST /v1/chat/completions?foo=1 HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}";
        let mut cur = Cursor::new(raw.to_vec());
        let req = read_request(&mut cur).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"{}");
    }
}
