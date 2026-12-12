use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use df::tract::*;
use ladspa::{DefaultValue, Plugin, PluginDescriptor, Port, PortConnection, PortDescriptor};
use ndarray::prelude::*;

const ATTEN_LIM_DEF: DefaultValue = DefaultValue::Maximum;
const ATTEN_LIM_MIN: f32 = 0.;
const ATTEN_LIM_MAX: f32 = 100.;
const PF_BETA_DEF: DefaultValue = DefaultValue::Minimum;
const PF_BETA_MIN: f32 = 0.;
const PF_BETA_MAX: f32 = 0.05;
const MIN_PROC_THRESH_DEF: DefaultValue = DefaultValue::Minimum;
const MIN_PROC_THRESH_MIN: f32 = -15.;
const MIN_PROC_THRESH_MAX: f32 = 35.;
const MAX_ERB_BUF_DEF: DefaultValue = DefaultValue::Maximum;
const MAX_ERB_BUF_MIN: f32 = -15.;
const MAX_ERB_BUF_MAX: f32 = 35.;
const MAX_DF_BUF_DEF: DefaultValue = DefaultValue::Maximum;
const MAX_DF_BUF_MIN: f32 = -15.;
const MAX_DF_BUF_MAX: f32 = 35.;
const MIN_PROC_BUF_DEF: DefaultValue = DefaultValue::Minimum;
const MIN_PROC_BUF_MIN: f32 = 0.;
const MIN_PROC_BUF_MAX: f32 = 10.;

const ID_MONO: u64 = 7843795;
const ID_STEREO: u64 = 7843796;

struct SendDfTract(DfTract);
// SAFETY: Each LADSPA plugin instance is exclusively owned and invoked sequentially
// by FFmpeg af_ladspa; shared MODEL_CACHE access is serialized by Mutex.
unsafe impl Send for SendDfTract {}

static MODEL_CACHE: OnceLock<Mutex<Option<SendDfTract>>> = OnceLock::new();

fn clone_or_init_df(channels: usize) -> Option<SendDfTract> {
    let cache = MODEL_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    if let Some(m) = guard.as_ref() {
        if m.0.ch == channels {
            return Some(SendDfTract(m.0.clone()));
        }
    }
    let df_params = DfParams::default();
    let r_params = RuntimeParams::default_with_ch(channels);
    let df = DfTract::new(df_params, &r_params).ok()?;
    let cloned = df.clone();
    *guard = Some(SendDfTract(df));
    Some(SendDfTract(cloned))
}

struct ControlState {
    atten_lim: f32,
    pf_beta: f32,
    min_thresh_db: f32,
    max_erb_thresh_db: f32,
    max_df_thresh_db: f32,
}

impl Default for ControlState {
    fn default() -> Self {
        Self {
            atten_lim: 100.,
            pf_beta: 0.,
            min_thresh_db: -15.,
            max_erb_thresh_db: 35.,
            max_df_thresh_db: 35.,
        }
    }
}

struct DfSyncPlugin {
    df: Option<SendDfTract>,
    ch: usize,
    hop: usize,
    in_buf: Vec<VecDeque<f32>>,
    out_buf: Vec<VecDeque<f32>>,
    inframe: Array2<f32>,
    outframe: Array2<f32>,
    ctrl: ControlState,
    bypass: bool,
}

impl DfSyncPlugin {
    fn new(channels: usize, sample_rate: u64) -> Self {
        let df = clone_or_init_df(channels);
        let (hop, bypass) = match df.as_ref() {
            Some(m) if m.0.sr as u64 == sample_rate && m.0.hop_size > 0 => (m.0.hop_size, false),
            _ => (480, true),
        };
        let in_buf = vec![VecDeque::with_capacity(hop * 4); channels];
        let mut out_buf = vec![VecDeque::with_capacity(hop * 4); channels];
        for ch_buf in out_buf.iter_mut() {
            ch_buf.resize(hop, 0.0f32);
        }
        Self {
            df,
            ch: channels,
            hop,
            in_buf,
            out_buf,
            inframe: Array2::zeros((channels, hop)),
            outframe: Array2::zeros((channels, hop)),
            ctrl: ControlState::default(),
            bypass,
        }
    }

    fn reset_buffers(&mut self) {
        for ch_buf in self.in_buf.iter_mut() {
            ch_buf.clear();
        }
        for ch_buf in self.out_buf.iter_mut() {
            ch_buf.clear();
            ch_buf.resize(self.hop, 0.0f32);
        }
    }
}

impl Plugin for DfSyncPlugin {
    fn activate(&mut self) {
        self.reset_buffers();
    }

    fn deactivate(&mut self) {
        self.reset_buffers();
    }

    fn run<'a>(&mut self, sample_count: usize, ports: &[&'a PortConnection<'a>]) {
        if sample_count == 0 {
            return;
        }
        let mut idx = 0usize;
        let mut inputs = Vec::with_capacity(self.ch);
        let mut outputs = Vec::with_capacity(self.ch);
        for _ in 0..self.ch {
            inputs.push(ports[idx].unwrap_audio());
            idx += 1;
        }
        for _ in 0..self.ch {
            outputs.push(ports[idx].unwrap_audio_mut());
            idx += 1;
        }

        if let Some(df_wrap) = self.df.as_mut() {
            let df = &mut df_wrap.0;
            for p in ports[idx..].iter() {
                let &v = p.unwrap_control();
                if !v.is_finite() {
                    continue;
                }
                match p.port.name {
                    "Attenuation Limit (dB)" => {
                        if (v - self.ctrl.atten_lim).abs() > f32::EPSILON {
                            self.ctrl.atten_lim = v;
                            df.set_atten_lim(v);
                        }
                    }
                    "Post Filter Beta" => {
                        if (v - self.ctrl.pf_beta).abs() > f32::EPSILON {
                            self.ctrl.pf_beta = v;
                            df.set_pf_beta(v);
                        }
                    }
                    "Min processing threshold (dB)" => {
                        if (v - self.ctrl.min_thresh_db).abs() > f32::EPSILON {
                            self.ctrl.min_thresh_db = v;
                            df.min_db_thresh = v;
                        }
                    }
                    "Max ERB processing threshold (dB)" => {
                        if (v - self.ctrl.max_erb_thresh_db).abs() > f32::EPSILON {
                            self.ctrl.max_erb_thresh_db = v;
                            df.max_db_erb_thresh = v;
                        }
                    }
                    "Max DF processing threshold (dB)" => {
                        if (v - self.ctrl.max_df_thresh_db).abs() > f32::EPSILON {
                            self.ctrl.max_df_thresh_db = v;
                            df.max_db_df_thresh = v;
                        }
                    }
                    _ => {}
                }
            }
        }

        if self.bypass || self.df.is_none() {
            for (i_ch, o_ch) in inputs.iter().zip(outputs.iter_mut()) {
                for (&s, o) in i_ch.iter().zip(o_ch.iter_mut()) {
                    *o = s;
                }
            }
            return;
        }

        // 1. Push incoming samples into per-channel input deque
        for (i_ch, in_q) in inputs.iter().zip(self.in_buf.iter_mut()) {
            in_q.extend(i_ch.iter().copied());
        }

        // 2. Synchronously process every complete hop_size frame (zero threads, zero sleep, zero drops)
        let df = match self.df.as_mut() {
            Some(d) => &mut d.0,
            None => return,
        };
        while self.in_buf[0].len() >= self.hop {
            for (in_q, mut row) in self.in_buf.iter_mut().zip(self.inframe.outer_iter_mut()) {
                for slot in row.iter_mut() {
                    *slot = in_q.pop_front().unwrap_or(0.0);
                }
            }
            if df.process(self.inframe.view(), self.outframe.view_mut()).is_err() {
                self.outframe.assign(&self.inframe);
            }
            for (row, out_q) in self.outframe.outer_iter().zip(self.out_buf.iter_mut()) {
                out_q.extend(row.iter().copied());
            }
        }

        // 3. Pop exact sample_count samples (invariant guarantees out_buf.len() >= sample_count + 1)
        for (out_q, o_ch) in self.out_buf.iter_mut().zip(outputs.iter_mut()) {
            for o in o_ch.iter_mut() {
                *o = out_q.pop_front().unwrap_or(0.0);
            }
        }
    }
}

fn control_ports() -> Vec<Port> {
    vec![
        Port {
            name: "Attenuation Limit (dB)",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(ATTEN_LIM_DEF),
            lower_bound: Some(ATTEN_LIM_MIN),
            upper_bound: Some(ATTEN_LIM_MAX),
        },
        Port {
            name: "Min processing threshold (dB)",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(MIN_PROC_THRESH_DEF),
            lower_bound: Some(MIN_PROC_THRESH_MIN),
            upper_bound: Some(MIN_PROC_THRESH_MAX),
        },
        Port {
            name: "Max ERB processing threshold (dB)",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(MAX_ERB_BUF_DEF),
            lower_bound: Some(MAX_ERB_BUF_MIN),
            upper_bound: Some(MAX_ERB_BUF_MAX),
        },
        Port {
            name: "Max DF processing threshold (dB)",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(MAX_DF_BUF_DEF),
            lower_bound: Some(MAX_DF_BUF_MIN),
            upper_bound: Some(MAX_DF_BUF_MAX),
        },
        Port {
            name: "Min Processing Buffer (frames)",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(MIN_PROC_BUF_DEF),
            lower_bound: Some(MIN_PROC_BUF_MIN),
            upper_bound: Some(MIN_PROC_BUF_MAX),
        },
        Port {
            name: "Post Filter Beta",
            desc: PortDescriptor::ControlInput,
            hint: None,
            default: Some(PF_BETA_DEF),
            lower_bound: Some(PF_BETA_MIN),
            upper_bound: Some(PF_BETA_MAX),
        },
    ]
}

#[no_mangle]
pub fn get_ladspa_descriptor(index: u64) -> Option<PluginDescriptor> {
    match index {
        0 => {
            let mut ports = vec![
                Port {
                    name: "Audio In",
                    desc: PortDescriptor::AudioInput,
                    ..Default::default()
                },
                Port {
                    name: "Audio Out",
                    desc: PortDescriptor::AudioOutput,
                    ..Default::default()
                },
            ];
            ports.extend(control_ports());
            Some(PluginDescriptor {
                unique_id: ID_MONO,
                label: "deep_filter_mono",
                properties: ladspa::PROP_NONE,
                name: "DeepFilter Mono (Sync)",
                maker: "Hendrik Schroter / NTL",
                copyright: "MIT/Apache",
                ports,
                new: |_, sr| Box::new(DfSyncPlugin::new(1, sr)),
            })
        }
        1 => {
            let mut ports = vec![
                Port {
                    name: "Audio In L",
                    desc: PortDescriptor::AudioInput,
                    ..Default::default()
                },
                Port {
                    name: "Audio In R",
                    desc: PortDescriptor::AudioInput,
                    ..Default::default()
                },
                Port {
                    name: "Audio Out L",
                    desc: PortDescriptor::AudioOutput,
                    ..Default::default()
                },
                Port {
                    name: "Audio Out R",
                    desc: PortDescriptor::AudioOutput,
                    ..Default::default()
                },
            ];
            ports.extend(control_ports());
            Some(PluginDescriptor {
                unique_id: ID_STEREO,
                label: "deep_filter_stereo",
                properties: ladspa::PROP_NONE,
                name: "DeepFilter Stereo (Sync)",
                maker: "Hendrik Schroter / NTL",
                copyright: "MIT/Apache",
                ports,
                new: |_, sr| Box::new(DfSyncPlugin::new(2, sr)),
            })
        }
        _ => None,
    }
}
