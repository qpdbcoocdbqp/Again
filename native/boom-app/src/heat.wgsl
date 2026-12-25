// Heat haze (weather.rs, Sky::Heat): the picture seen through rising hot air. Rows of the image are pushed sideways
// and a little up and down by slow waves that climb the screen; the lower part of the view (the hot floor) shimmers
// most. Runs on the HDR image before tonemapping.
#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

struct Heat {
    time: f32,
    strength: f32, // largest offset, as a share of the screen width
    aspect: f32,   // width / height
    _pad: f32,
}

@group(0) @binding(0) var screen: texture_2d<f32>;
@group(0) @binding(1) var screen_sampler: sampler;
@group(0) @binding(2) var<uniform> heat: Heat;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let t = heat.time;
    // waves move up the screen (uv.y grows downward), at a few scales so the pattern never repeats visibly
    let y = uv.y * 38.0 + t * 2.6;
    let x = uv.x * heat.aspect * 22.0;
    let dx = sin(y + 1.7 * sin(x * 0.55 + t * 0.9)) * 0.6
           + sin(y * 2.3 - x * 0.35 + t * 1.7) * 0.3
           + sin(y * 5.1 + x * 0.8 + t * 3.1) * 0.1;
    let dy = sin(x * 0.9 + uv.y * 25.0 + t * 2.0) * 0.5 + sin(x * 2.1 - t * 1.3) * 0.2;
    // stronger towards the bottom of the view, fading at the edges so the border does not smear
    let low = smoothstep(0.15, 1.0, uv.y);
    let edge = smoothstep(0.0, 0.03, uv.x) * smoothstep(1.0, 0.97, uv.x) * smoothstep(0.0, 0.03, uv.y) * smoothstep(1.0, 0.97, uv.y);
    let k = heat.strength * (0.35 + 0.65 * low) * edge;
    let offset = vec2<f32>(dx, dy * heat.aspect * 0.5) * k;
    return textureSample(screen, screen_sampler, uv + offset);
}
