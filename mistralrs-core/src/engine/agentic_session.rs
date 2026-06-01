use std::collections::HashMap;
use std::io::Cursor;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use either::Either;
use image::{DynamicImage, ImageFormat};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::{AudioInput, MessageContent, NormalRequest, RequestMessage, VideoInput};

const MAX_SESSIONS: usize = 128;
const SESSION_TTL: Duration = Duration::from_secs(30 * 60);

/// A stored agentic conversation, tool call/response messages included.
#[derive(Clone)]
pub struct AgenticSessionEntry {
    pub messages: Vec<IndexMap<String, MessageContent>>,
    /// images = [user_images[..user_image_count], tool_images[user_image_count..]]
    pub images: Vec<DynamicImage>,
    pub videos: Vec<VideoInput>,
    pub audios: Vec<AudioInput>,
    /// How many entries at the start of `images` came from the user (rest are tool-generated).
    pub user_image_count: usize,
    /// How many entries at the start of `videos` came from the user.
    pub user_video_count: usize,
    /// How many entries at the start of `audios` came from the user (tools never generate audio).
    pub user_audio_count: usize,
    last_accessed: Instant,
}

/// Agentic conversation state, keyed by session ID. Also supports content-based matching for clients that don't pass an ID.
pub struct AgenticSessionStore {
    sessions: HashMap<String, AgenticSessionEntry>,
    approved_agent_sessions: HashMap<String, Instant>,
}

impl Default for AgenticSessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AgenticSessionStore {
    pub fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            approved_agent_sessions: HashMap::new(),
        }
    }

    pub fn approve_agent_actions(&mut self, session_id: impl Into<String>) {
        self.evict();
        self.approved_agent_sessions
            .insert(session_id.into(), Instant::now());
    }

    pub fn agent_actions_approved(&mut self, session_id: &str) -> bool {
        self.evict();
        let Some(last_accessed) = self.approved_agent_sessions.get_mut(session_id) else {
            return false;
        };
        *last_accessed = Instant::now();
        true
    }

    /// Updates `last_accessed`.
    pub fn get(&mut self, session_id: &str) -> Option<AgenticSessionEntry> {
        let entry = self.sessions.get_mut(session_id)?;
        entry.last_accessed = Instant::now();
        Some(entry.clone())
    }

    /// Find a stored session whose user-visible messages (no tool turns) are a prefix of `incoming`.
    pub fn find_by_messages(
        &mut self,
        incoming: &[IndexMap<String, MessageContent>],
    ) -> Option<(String, AgenticSessionEntry)> {
        // Need at least 2 messages (system/user + assistant) to match meaningfully.
        if incoming.len() < 2 {
            return None;
        }

        for (id, entry) in &mut self.sessions {
            let stored_visible = user_visible_messages(&entry.messages);
            if stored_visible.len() > incoming.len() {
                continue;
            }

            let matches = stored_visible
                .iter()
                .zip(incoming.iter())
                .all(|(stored, inc)| messages_match(stored, inc));

            if matches && !stored_visible.is_empty() {
                entry.last_accessed = Instant::now();
                return Some((id.clone(), entry.clone()));
            }
        }

        None
    }

    /// Save or update. Evicts stale entries if needed.
    pub fn save(&mut self, session_id: String, entry: AgenticSessionEntry) {
        self.evict();
        self.sessions.insert(session_id, entry);
    }

    /// Returns whether the session existed.
    pub fn delete(&mut self, session_id: &str) -> bool {
        self.approved_agent_sessions.remove(session_id);
        self.sessions.remove(session_id).is_some()
    }

    pub fn list_ids(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }

    pub fn export(&mut self, session_id: &str) -> Result<Option<SerializedSession>> {
        let Some(entry) = self.get(session_id) else {
            return Ok(None);
        };
        Ok(Some(SerializedSession::from_entry(&entry)?))
    }

    /// Replaces any existing entry with the same ID.
    pub fn import(&mut self, session_id: String, serialized: SerializedSession) -> Result<()> {
        let entry = serialized.into_entry()?;
        self.save(session_id, entry);
        Ok(())
    }

    /// Clone the first `num_turns` complete turns of `src` into `dest`. A turn ends at the first
    /// `role: assistant` message that has no `tool_calls` field. Images and videos are copied as-is.
    pub fn fork(&mut self, src: &str, dest: String, num_turns: usize) -> Result<()> {
        let entry = self
            .get(src)
            .ok_or_else(|| anyhow::anyhow!("source session {src} not found"))?;

        let mut turns_seen = 0;
        let mut cutoff: Option<usize> = None;
        for (i, m) in entry.messages.iter().enumerate() {
            let role = m
                .get("role")
                .and_then(|r| match r {
                    Either::Left(s) => Some(s.as_str()),
                    _ => None,
                })
                .unwrap_or("");
            if role == "assistant" && !m.contains_key("tool_calls") {
                turns_seen += 1;
                if turns_seen == num_turns {
                    cutoff = Some(i);
                    break;
                }
            }
        }
        let messages = match cutoff {
            Some(i) => entry.messages[..=i].to_vec(),
            None => entry.messages.clone(),
        };
        let forked = AgenticSessionEntry::new(
            messages,
            entry.images.clone(),
            entry.videos.clone(),
            entry.audios.clone(),
            entry.user_image_count,
            entry.user_video_count,
            entry.user_audio_count,
        );
        self.save(dest, forked);
        Ok(())
    }

    /// Drop expired and over-limit entries.
    fn evict(&mut self) {
        let now = Instant::now();

        self.sessions
            .retain(|_, entry| now.duration_since(entry.last_accessed) < SESSION_TTL);
        self.approved_agent_sessions
            .retain(|_, last_accessed| now.duration_since(*last_accessed) < SESSION_TTL);

        while self.sessions.len() >= MAX_SESSIONS {
            let oldest = self
                .sessions
                .iter()
                .min_by_key(|(_, e)| e.last_accessed)
                .map(|(k, _)| k.clone());
            if let Some(key) = oldest {
                self.sessions.remove(&key);
            } else {
                break;
            }
        }
    }
}

impl AgenticSessionEntry {
    pub fn new(
        messages: Vec<IndexMap<String, MessageContent>>,
        images: Vec<DynamicImage>,
        videos: Vec<VideoInput>,
        audios: Vec<AudioInput>,
        user_image_count: usize,
        user_video_count: usize,
        user_audio_count: usize,
    ) -> Self {
        Self {
            messages,
            images,
            videos,
            audios,
            user_image_count,
            user_video_count,
            user_audio_count,
            last_accessed: Instant::now(),
        }
    }
}

/// User-visible messages only, skipping tool call/response messages.
fn user_visible_messages(
    messages: &[IndexMap<String, MessageContent>],
) -> Vec<&IndexMap<String, MessageContent>> {
    messages
        .iter()
        .filter(|msg| !is_tool_message(msg))
        .collect()
}

/// True for tool call / tool response messages.
fn is_tool_message(msg: &IndexMap<String, MessageContent>) -> bool {
    let role = msg
        .get("role")
        .and_then(|r| match r {
            Either::Left(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("");

    if role == "tool" {
        return true;
    }

    // Assistant messages with tool_calls.
    if msg.contains_key("tool_calls") {
        return true;
    }

    false
}

fn messages_match(
    a: &IndexMap<String, MessageContent>,
    b: &IndexMap<String, MessageContent>,
) -> bool {
    a.get("role") == b.get("role")
        && a.get("content") == b.get("content")
        && a.get("tool_calls") == b.get("tool_calls")
}

/// Splice stored tool call/response messages back into an incoming request between matched user-visible messages.
pub fn splice_session_into_request(request: &mut NormalRequest, entry: &AgenticSessionEntry) {
    let incoming = match &mut request.messages {
        RequestMessage::Chat { messages, .. } | RequestMessage::MultimodalChat { messages, .. } => {
            messages
        }
        _ => return,
    };

    let stored = &entry.messages;

    let mut result: Vec<IndexMap<String, MessageContent>> = Vec::new();
    let mut incoming_idx = 0;
    let mut stored_idx = 0;

    while stored_idx < stored.len() && incoming_idx < incoming.len() {
        let stored_msg = &stored[stored_idx];

        if is_tool_message(stored_msg) {
            result.push(stored_msg.clone());
            stored_idx += 1;
        } else {
            let incoming_msg = &incoming[incoming_idx];
            if messages_match(stored_msg, incoming_msg) {
                result.push(stored_msg.clone());
                stored_idx += 1;
                incoming_idx += 1;
            } else {
                // Conversation diverged. Stop splicing.
                break;
            }
        }
    }

    // Drain trailing tool messages after the last matched user-visible message.
    while stored_idx < stored.len() && is_tool_message(&stored[stored_idx]) {
        result.push(stored[stored_idx].clone());
        stored_idx += 1;
    }

    while incoming_idx < incoming.len() {
        result.push(incoming[incoming_idx].clone());
        incoming_idx += 1;
    }

    *incoming = result;

    if !entry.images.is_empty() || !entry.videos.is_empty() || !entry.audios.is_empty() {
        super::agentic_loop::upgrade_to_multimodal(request);

        // Split stored media at the user/tool boundary.
        let tool_images = &entry.images[entry.user_image_count.min(entry.images.len())..];
        let tool_videos = &entry.videos[entry.user_video_count.min(entry.videos.len())..];

        if !entry.images.is_empty() {
            let req_images = super::agentic_loop::get_images_mut(request);
            if req_images.is_empty() {
                // Text-only follow-up: restore all stored images (user + tool).
                *req_images = entry.images.clone();
            } else {
                // Incoming has user images: keep them, append tool-generated ones.
                req_images.extend_from_slice(tool_images);
            }
        }

        if !entry.videos.is_empty() {
            let req_videos = super::agentic_loop::get_videos_mut(request);
            if req_videos.is_empty() {
                *req_videos = entry.videos.clone();
            } else {
                req_videos.extend_from_slice(tool_videos);
            }
        }

        if !entry.audios.is_empty() {
            let req_audios = super::agentic_loop::get_audios_mut(request);
            if req_audios.is_empty() {
                // Text-only follow-up: restore stored audios.
                *req_audios = entry.audios.clone();
            }
            // If incoming has audios, they are the ground truth — tools never generate audio.
        }
    }
}

/// Wire format. Images and video frames are base64 PNGs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct SerializedSession {
    #[cfg_attr(feature = "utoipa", schema(value_type = Vec<serde_json::Value>))]
    pub messages: Vec<IndexMap<String, MessageContent>>,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub videos: Vec<SerializedVideo>,
    #[serde(default)]
    pub audios: Vec<SerializedAudio>,
    #[serde(default)]
    #[cfg_attr(feature = "utoipa", schema(value_type = Vec<serde_json::Value>))]
    pub files: Vec<crate::files::File>,
    /// None in legacy sessions: treated as all-user (tool_count = 0).
    #[serde(default)]
    pub user_image_count: Option<usize>,
    #[serde(default)]
    pub user_video_count: Option<usize>,
    #[serde(default)]
    pub user_audio_count: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct SerializedVideo {
    pub fps: f64,
    pub frames: Vec<String>,
    pub total_num_frames: usize,
    pub sampled_indices: Vec<usize>,
}

/// Audio serialized as base64 little-endian f32 PCM samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct SerializedAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: String,
}

impl SerializedSession {
    pub fn from_entry(entry: &AgenticSessionEntry) -> Result<Self> {
        let images = entry
            .images
            .iter()
            .map(encode_png_base64)
            .collect::<Result<Vec<_>>>()?;

        let videos = entry
            .videos
            .iter()
            .map(SerializedVideo::from_video)
            .collect::<Result<Vec<_>>>()?;

        let audios = entry
            .audios
            .iter()
            .map(SerializedAudio::from_audio)
            .collect();

        Ok(Self {
            messages: entry.messages.clone(),
            images,
            videos,
            audios,
            files: Vec::new(),
            user_image_count: Some(entry.user_image_count),
            user_video_count: Some(entry.user_video_count),
            user_audio_count: Some(entry.user_audio_count),
        })
    }

    pub fn into_entry(self) -> Result<AgenticSessionEntry> {
        let images = self
            .images
            .iter()
            .map(|s| decode_png_base64(s))
            .collect::<Result<Vec<_>>>()?;

        let videos = self
            .videos
            .into_iter()
            .map(SerializedVideo::into_video)
            .collect::<Result<Vec<_>>>()?;

        let audios = self
            .audios
            .into_iter()
            .map(SerializedAudio::into_audio)
            .collect::<Result<Vec<_>>>()?;

        let n_img = images.len();
        let n_vid = videos.len();
        let n_aud = audios.len();
        Ok(AgenticSessionEntry {
            messages: self.messages,
            images,
            videos,
            audios,
            // Legacy sessions (no counts): conservatively assume all media are user-provided.
            user_image_count: self.user_image_count.unwrap_or(n_img),
            user_video_count: self.user_video_count.unwrap_or(n_vid),
            user_audio_count: self.user_audio_count.unwrap_or(n_aud),
            last_accessed: Instant::now(),
        })
    }
}

impl SerializedVideo {
    fn from_video(video: &VideoInput) -> Result<Self> {
        let frames = video
            .frames
            .iter()
            .map(encode_png_base64)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            fps: video.fps,
            frames,
            total_num_frames: video.total_num_frames,
            sampled_indices: video.sampled_indices.clone(),
        })
    }

    fn into_video(self) -> Result<VideoInput> {
        let frames = self
            .frames
            .iter()
            .map(|s| decode_png_base64(s))
            .collect::<Result<Vec<_>>>()?;
        Ok(VideoInput {
            frames,
            fps: self.fps,
            total_num_frames: self.total_num_frames,
            sampled_indices: self.sampled_indices,
        })
    }
}

impl SerializedAudio {
    fn from_audio(audio: &AudioInput) -> Self {
        let bytes: Vec<u8> = audio.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        Self {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            samples: BASE64.encode(&bytes),
        }
    }

    fn into_audio(self) -> Result<AudioInput> {
        let bytes = BASE64
            .decode(&self.samples)
            .context("base64 decoding audio")?;
        let samples = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(AudioInput {
            samples,
            sample_rate: self.sample_rate,
            channels: self.channels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        sampler::SamplingParams, AudioInput, NormalRequest, RequestMessage, Response, VideoInput,
    };
    use image::{Rgb, RgbImage};
    use tokio::sync::mpsc;

    fn audio(sample_rate: u32) -> AudioInput {
        AudioInput {
            samples: vec![0.0],
            sample_rate,
            channels: 1,
        }
    }

    fn image_rgb(r: u8, g: u8, b: u8) -> DynamicImage {
        let mut img = RgbImage::new(1, 1);
        img.put_pixel(0, 0, Rgb([r, g, b]));
        DynamicImage::ImageRgb8(img)
    }

    fn video(r: u8) -> VideoInput {
        VideoInput {
            frames: vec![image_rgb(r, 0, 0)],
            fps: 1.0,
            total_num_frames: 1,
            sampled_indices: vec![0],
        }
    }

    fn sampling() -> SamplingParams {
        SamplingParams {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            top_n_logprobs: 0,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop_toks: None,
            max_len: None,
            logits_bias: None,
            n_choices: 1,
            dry_params: None,
        }
    }

    fn req(
        images: Vec<DynamicImage>,
        audios: Vec<AudioInput>,
        videos: Vec<VideoInput>,
    ) -> NormalRequest {
        let (tx, _) = mpsc::channel::<Response>(1);
        NormalRequest::new_simple(
            RequestMessage::MultimodalChat {
                images,
                audios,
                videos,
                messages: vec![],
                enable_thinking: None,
                reasoning_effort: None,
            },
            sampling(),
            tx,
            0,
            None,
            None,
        )
    }

    fn entry(
        images: Vec<DynamicImage>,
        audios: Vec<AudioInput>,
        videos: Vec<VideoInput>,
        user_image_count: usize,
        user_video_count: usize,
        user_audio_count: usize,
    ) -> AgenticSessionEntry {
        AgenticSessionEntry::new(
            vec![],
            images,
            videos,
            audios,
            user_image_count,
            user_video_count,
            user_audio_count,
        )
    }

    fn get_audios(r: &NormalRequest) -> &Vec<AudioInput> {
        match &r.messages {
            RequestMessage::MultimodalChat { audios, .. } => audios,
            _ => panic!("not multimodal"),
        }
    }

    fn get_images(r: &NormalRequest) -> &Vec<DynamicImage> {
        match &r.messages {
            RequestMessage::MultimodalChat { images, .. } => images,
            _ => panic!("not multimodal"),
        }
    }

    fn get_videos(r: &NormalRequest) -> &Vec<VideoInput> {
        match &r.messages {
            RequestMessage::MultimodalChat { videos, .. } => videos,
            _ => panic!("not multimodal"),
        }
    }

    fn px(img: &DynamicImage) -> [u8; 3] {
        img.to_rgb8().get_pixel(0, 0).0
    }

    // ---- Audio ----

    #[test]
    fn audio_accumulated_keeps_incoming() {
        // CLI accumulates [a1, a2] on turn 2; session only has [a1] from turn 1.
        // Expected: incoming list [a1, a2] is preserved unchanged.
        let e = entry(vec![], vec![audio(16000)], vec![], 0, 0, 1);
        let mut r = req(vec![], vec![audio(16000), audio(44100)], vec![]);
        splice_session_into_request(&mut r, &e);
        let a = get_audios(&r);
        assert_eq!(a.len(), 2);
        assert_eq!(a[0].sample_rate, 16000);
        assert_eq!(a[1].sample_rate, 44100);
    }

    #[test]
    fn audio_different_file_same_count_keeps_incoming() {
        // Same count but different file — the fragile case the old length check missed.
        let e = entry(vec![], vec![audio(16000)], vec![], 0, 0, 1);
        let mut r = req(vec![], vec![audio(44100)], vec![]);
        splice_session_into_request(&mut r, &e);
        let a = get_audios(&r);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].sample_rate, 44100);
    }

    #[test]
    fn audio_text_only_restores_session() {
        // Text-only follow-up: incoming has no audio; restore from session.
        let e = entry(vec![], vec![audio(16000)], vec![], 0, 0, 1);
        let mut r = req(vec![], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let a = get_audios(&r);
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].sample_rate, 16000);
    }

    // ---- Images ----

    #[test]
    fn image_new_user_keeps_tool_tail() {
        // Session: [user_img(red), tool_img(green)], user_count=1.
        // Incoming: [user_img2(blue)].
        // Expected: [blue (new user), green (tool preserved)].
        let e = entry(
            vec![image_rgb(255, 0, 0), image_rgb(0, 255, 0)],
            vec![],
            vec![],
            1,
            0,
            0,
        );
        let mut r = req(vec![image_rgb(0, 0, 255)], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let imgs = get_images(&r);
        assert_eq!(imgs.len(), 2);
        assert_eq!(px(&imgs[0]), [0, 0, 255]);
        assert_eq!(px(&imgs[1]), [0, 255, 0]);
    }

    #[test]
    fn image_text_only_restores_all() {
        // Text-only follow-up: restore all stored images (user + tool).
        let e = entry(
            vec![image_rgb(255, 0, 0), image_rgb(0, 255, 0)],
            vec![],
            vec![],
            1,
            0,
            0,
        );
        let mut r = req(vec![], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let imgs = get_images(&r);
        assert_eq!(imgs.len(), 2);
        assert_eq!(px(&imgs[0]), [255, 0, 0]);
        assert_eq!(px(&imgs[1]), [0, 255, 0]);
    }

    #[test]
    fn image_same_count_different_file_keeps_incoming() {
        // Old code overwrote in this case; new code keeps incoming.
        let e = entry(vec![image_rgb(255, 0, 0)], vec![], vec![], 1, 0, 0);
        let mut r = req(vec![image_rgb(0, 0, 255)], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let imgs = get_images(&r);
        assert_eq!(imgs.len(), 1);
        assert_eq!(px(&imgs[0]), [0, 0, 255]);
    }

    #[test]
    fn image_no_tool_images_no_extra_appended() {
        // Session has 2 user images, no tool images. Incoming has 1 new image.
        // Expected: just the incoming image (no stale user images appended).
        let e = entry(
            vec![image_rgb(255, 0, 0), image_rgb(0, 255, 0)],
            vec![],
            vec![],
            2,
            0,
            0,
        );
        let mut r = req(vec![image_rgb(0, 0, 255)], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let imgs = get_images(&r);
        assert_eq!(imgs.len(), 1);
        assert_eq!(px(&imgs[0]), [0, 0, 255]);
    }

    // ---- Videos ----

    #[test]
    fn video_new_user_keeps_tool_tail() {
        // Same boundary logic as images, verified for video.
        let e = entry(vec![], vec![], vec![video(255), video(128)], 0, 1, 0);
        let mut r = req(vec![], vec![], vec![video(64)]);
        splice_session_into_request(&mut r, &e);
        let vids = get_videos(&r);
        assert_eq!(vids.len(), 2);
        assert_eq!(px(&vids[0].frames[0]), [64, 0, 0]);
        assert_eq!(px(&vids[1].frames[0]), [128, 0, 0]);
    }

    #[test]
    fn video_text_only_restores_all() {
        let e = entry(vec![], vec![], vec![video(255), video(128)], 0, 1, 0);
        let mut r = req(vec![], vec![], vec![]);
        splice_session_into_request(&mut r, &e);
        let vids = get_videos(&r);
        assert_eq!(vids.len(), 2);
        assert_eq!(px(&vids[0].frames[0]), [255, 0, 0]);
        assert_eq!(px(&vids[1].frames[0]), [128, 0, 0]);
    }
}

fn encode_png_base64(img: &DynamicImage) -> Result<String> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .context("encoding image as PNG")?;
    Ok(BASE64.encode(&buf))
}

fn decode_png_base64(s: &str) -> Result<DynamicImage> {
    let bytes = BASE64.decode(s).context("base64 decoding image")?;
    image::load_from_memory(&bytes).context("loading image bytes")
}
