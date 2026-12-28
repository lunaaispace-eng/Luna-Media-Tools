# Luna-Media-Tools

General image and video tools for ComfyUI, fifteen nodes in one pack:
- save an image;
- save a video on the GPU;
- load a video with its sound;
- cast a batch to fp16;
- remove the VAE pixel grid;
- draw an Ideogram 4 prompt on a canvas;
- overlay a watermark;
- switch other nodes on and off;
- upscale with NVIDIA RTX VFX;
- add in-between frames with RTX frame generation;
- upscale a video with RelayVSR straight to a file;
- take the fine grain an image upscaler invents back out;
- load up to nine pictures for an image edit or a new image, each with its role and its own size;
- set the size of the image to generate, from ratios, social media, print, cinema, display or image-model presets.

Every node:
- has its display name as its id;
- sits in the category `Luna-Media-Tools`;
- has an (i) help button on its title bar. The big ones also have a chevron that folds the settings away.

## Install

Clone or copy this folder into `ComfyUI/custom_nodes/`, then restart ComfyUI:

```
cd ComfyUI/custom_nodes
git clone https://github.com/lunaaispace-eng/Luna-Media-Tools
```

- Dependencies are in `requirements.txt`: Pillow, numpy, psutil. Everything else comes with ComfyUI.
- The two RTX nodes also need NVIDIA RTX VFX (`nvvfx`, the `nvidia-vfx` package, 0.2.0.0 or newer) when they run. The pack
  loads without it.
- Install it into the Python that runs ComfyUI, then restart ComfyUI:

```
python_embeded\python.exe -m pip install nvidia-vfx
```

- For a venv install: `python -m pip install nvidia-vfx`.
- The RTX nodes need an NVIDIA RTX GPU and a current driver.
- If `nvvfx` is missing, the node's error message gives the same steps.

## Node tree

- **Luna-SaveImage**: Saves images, with optional workflow metadata.
- **Luna-SaveVideo**: Encodes an image batch to video on the GPU (NVENC).
  In a managed ShotList workflow, the final film appears after the last scene and its delivery audio finish encoding.
  Each finished film gets its own numbered filename. Cancelling and resetting a run discards its unfinished film.
- **Luna-LoadVideo**: Loads a video as frames with its sound. The preview estimates the cost. The load report gives any frames trimmed for the H3 or LTX grid before every_nth sampling.
- **Luna-ImagePrecision**: Casts an image batch to fp16 or fp32 to save RAM.
- **Luna-Degrid**: Removes the 2px VAE pixel grid; wire after VAE Decode.
- **Luna-Ideogram**: Draw regions on a canvas; builds the Ideogram 4 JSON prompt.
- **Luna-Watermark**: Overlays a watermark on images or video frames.
- **Luna-StatusSwitch**: Mutes or bypasses connected nodes from one on/off switch.
- **Luna-RTXUpscaler**: RTX denoise, deblur and upscale, each with its own strength.
- **Luna-RTXFrameGen**: Adds in-between frames with NVIDIA RTX frame generation. Wire the source frame rate into `fps`
  (unwired 24); its `fps` output (fps x multiplier, x2 in timestep mode) goes to Luna-SaveVideo or Luna-RelayVSR
  `frame_rate`.
- **Luna-MetaBatch**: Runs the graph once per batch, so one video is written across several queued runs.
- **Luna-RelayVSR**: RelayVSR video upscale straight to a file, one window at a time, so 4K fits in RAM. `fine_detail`
  and `broad_detail` turn down what the model adds below 3 px (grain sharpened into grit) and above 8 px (shifts of light);
  at 1 / 1 the frames are the native graph's.
- **Luna-UpscaleDetail**: Goes after an image upscaler (Kandinsky Image SR, SeedVR2, RTX). Takes out the fine grain the
  upscaler paints (e.g. Kandinsky's crackle over skin) and keeps its sharper edges, lashes and hair. Wire `after_upscale`
  from the upscaler and `before_upscale` from the same output that feeds the upscaler.
- **Luna-ImageLoader**: Up to 9 picture cards, @image1…@image9 in the prompt, each with a role (edit base, reference, style,
  composition) and its own size, for example an H3 video size such as `16:9 2 MP (1920x1088)`: filled and cropped to it,
  never stretched; ⚙ Target (MiniMax Image, Qwen, General) sends the edit base first as `image_1` for the models
  that edit `image_1`, and each card shows the tag its @ name becomes; out as `width`, `height`, `asset_brief`, `refs` (for the
  Luna-LLM-Tools writers, with the @ names map) and `image_1…image_9`.
- **Luna-ImageResolution**: The size to generate and an empty latent in the chosen model's own shape (MiniMax H3 Image,
  Qwen-Image 2.1, MOSS-Image, Fibo 2.0, Krea 2, Z-Image Turbo, Flux.1, Flux.2, SDXL). `MiniMax H3 Video` lists the exact
  frame sizes of H3 videos, the same names as on the loaders, for pictures made with any image model. Custom sizes from
  `ComfyUI/user/luna/resolutions.json`.

## Replaces

- Luna-Media-Tools replaces ComfyUI-SaveSimple (general nodes), ComfyUI-Ideogram4-Luna and ComfyUI-LunaTools.
- It carries a copy of the VAE de-grid from ComfyUI-DeGrid. That standalone pack stays available.
- Node ids changed with the rename: in workflows saved with the old nodes, swap those nodes for the new ones.
- Remove the old folders from `custom_nodes` when you install this pack, except ComfyUI-DeGrid, whose node id differs.

## Tests

Run from the `tests` folder with pytest:

```
python -m pytest . --rootdir=.
```

- `python -m unittest discover -s tests` runs a part of them.
- The registration test needs a ComfyUI folder: set `COMFYUI_DIR` to it.

## Licence

- GPL-3.0, see [LICENSE](LICENSE).
- Derived code and its licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The three `luna_theme`, `luna_help`, `luna_collapse` frontend kit files are Apache-2.0.
