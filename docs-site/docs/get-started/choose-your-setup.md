---
title: Choose your setup
description: Choose Basic, GPU or Full and follow its installation path.
---

# Choose your setup

Every tier makes a complete film with titles and music. Pick the one your hardware can run.
**Start with Basic if you are unsure**: you can switch tiers later and keep your work.

| Tier | What changes in the film | Install |
|---|---|---|
| **Basic** | Dates, favourites, people and places guide the edit; small CPU classifiers read the pictures. Output is up to 1080p. | [Docker Compose](./quick-start.md), [NAS](../run/nas.md) or [native Mac/Linux](../run/uv-pip.md) (an Intel Mac gets a [reduced install](../run/uv-pip.md#intel-mac)) |
| **GPU** | Adds picture descriptions, document/sensitive-content checks and a family-viewing pre-screen. | Choose **GPU** in [Quick start](./quick-start.md) or the [setup builder](/setup); on Apple Silicon use [native Mac](../run/uv-pip.md#apple-silicon) |
| **Full** | Adds a text reader that refines the draft. | Choose **Full** in [Quick start](./quick-start.md) or the [setup builder](/setup); on Apple Silicon use [native Mac](../run/uv-pip.md#apple-silicon) |

For an existing cluster, [Kubernetes](../run/kubernetes.md) covers all three tiers.
[Compare the same source material](../better/tier-example.md) to see what the tiers can change.

## Basic: start with the film {#basic-start-with-the-film}

Basic runs on the app's CPU without a separate model server. Allow two cores, 4 GiB for the app,
and about 25 GB of app data plus 0.35 GB per 1,000 pictures, plus the images and finished films.
A plain NAS does the whole job.

The first cut prepares the pictures it needs; later cuts reuse that work. Rendering still runs
each time. Start with a small album to get a film before preparing a large period.

## GPU: understand more of the pictures {#gpu-understand-more-of-the-pictures}

GPU adds inference, a caption service and the Laya family-viewing check. On NVIDIA, the Compose
route starts the inference and caption containers together. On Apple Silicon, the native app
uses Metal and a local caption server. A NAS can use services on a separate NVIDIA machine.

Allow room for the models as well as the app: the GPU Compose app limit is 8 GiB, with separate
limits for its model services. Check [hardware and memory requirements](../run/requirements.md).
Review the cut before sharing; model checks can miss things.

## Full: refine the draft {#full-refine-the-draft}

Full needs the GPU setup and an explicitly enabled reader with a 32k context window. Native
installs can run the app-owned reader; Docker and Kubernetes connect to a reader server.
[Reader setup](../better/reader.md) covers local and hosted choices.

The reader receives annotation text, including people and places. Each proposed edit must pass
the selection checks. If refinement fails, the app keeps the rules draft and reports why.

## What each tier includes {#what-you-give-up-with-basic}

| Feature | Basic | GPU | Full |
|---|---|---|---|
| Dates, favourites, people, trips, titles and bundled music | Yes | Yes | Yes |
| Captions and additional sharing checks | No | Yes | Yes |
| Text-reader refinement | No | No | Yes |
| Maximum resolution | 1080p | 4K when the renderer supports it | 4K when the renderer supports it |
| Generated music | Optional | Optional | Optional |
| Walls and mosaics of pictures | Yes | Yes | Yes |

Hardware video encoding speeds up rendering and does not select the GPU tier.
[Encoding](../run/hardware.md), [remote rendering](../better/gpu-render.md) and
[generated music](../better/music.md) can be configured separately.
A reader on Basic picks the music mood (and names special days when model titles are on); it
does not turn on Full selection by itself.

## What each effect needs {#effects-by-machine}

Effects are the drawn parts of a film: today, [walls and mosaics](../make/photos-and-live-photos.md#walls-and-mosaics).
Some cost no more than the photos around them, others would need a graphics chip. The tier decides
which ones a film may use:

- **Basic** uses the ones a processor can draw.
- **GPU** and **Full** may use all of them.
- **Auto** goes by the machine that renders the film.
- A [render worker](../better/gpu-render.md) draws none yet, whatever the tier.

| Effect | Small NAS, processor only | Mac or PC with a graphics chip | Render worker |
|---|---|---|---|
| Walls and mosaics | Yes | Yes | Not yet |

This is the processor time for one second of film, in seconds, with 6, 10 and 15 pictures. The film
usually draws a group twice: once to know its length, once on the beat of the song.

| | 1080p | 1080p HDR | 4K | 4K HDR |
|---|---|---|---|---|
| A photo | 4.6 to 4.7 | 6.1 to 7.0 | 8.3 | 12.2 |
| A group, drawn once | 1.4 to 2.3 | 3.1 to 4.9 | 5.3 to 7.2 | 11.3 to 13.9 |
| A group in a film, drawn twice | 2.8 to 4.6 | 6.1 to 9.8 | 10.7 to 14.4 | 22.6 to 27.8 |
| Memory for a photo | 500 MB | 530 MB | 600 MB | 880 MB |
| Memory for a group | up to 500 MB | up to 640 MB | up to 1.2 GB | up to 1.6 GB |

At 1080p, a group in a film takes no more than photos shown for the same time; in HDR up to 1.6 times
as much. At 4K it takes 1.3 to 2.3 times as much. The number of pictures hardly matters. Basic makes films up to
1080p, so a plain NAS never draws one at 4K.

These numbers come from a container with 4 processors and 4 GB on a fast, busy Mac. **It is a
stand-in for a small NAS, not one:** a real NAS processor can be several times slower, for the
photos as well as for the groups. Run `make effects-bench` in a clone of the repository to measure
your own machine.

## Change services later

Use **Settings** for inference and caption URLs and the reader's URL, model and enabled switch.
A locked field names the [configuration source](../run/config-file.md#where-a-setting-comes-from)
that controls it. Compatible facts and review decisions survive a tier change.

After changing tiers, use **Download models** in Settings if it appears, then
[check the new configuration](../reference/installation-help.md#read-preflight). The resolved
tier and its required checks must agree with what you requested. Then [make a film](./first-film.mdx).
