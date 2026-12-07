# Chapter 6 corrected experiment resource assessment

Assessment date: 2026-12-07. No full-graph forward pass, backpropagation, or training allocation was executed during the corrected-pipeline preflight. The user subsequently confirmed that the existing hardware successfully supports the intended experiments.

## Current status

The hardware-purchase, machine-change, architecture-restriction, and architecture-redesign recommendations in the original static assessment are superseded. They were based on theoretical memory estimates rather than a failure of the established experiments. They are retained below only as historical planning context and are not requirements or blockers.

The experimental protocol remains unchanged: preserve the existing full-graph GCN, GraphSAGE, and GAT implementations, graph construction, training configuration, and evaluation procedures on the existing hardware.

## Observed workload and hardware

| Item | Value |
|---|---:|
| Original / corrected primary encoder directed edges | 10,949,638 / 10,948,680 |
| Node types / relation types after reverse generation | 13 / 214 |
| Nodes | 97,236 |
| Feature width / dtype | 100 / float32 |
| Base feature tensor payload | 38,894,400 bytes (37.1 MiB) |
| CPU RAM | 17,007,652,864 bytes (15.84 GiB) |
| Available RAM when inspected | 7,187,730,432 bytes (6.69 GiB) |
| GPU | NVIDIA GeForce GTX 1650 Ti |
| GPU memory / free when inspected | 4,096 / 3,927 MiB |

The preflight deliberately skipped full encoder forward passes because 10,948,680 edges exceeded its resource-safe two-million-edge threshold.

## Static graph construction

An int64 COO edge index needs a theoretical minimum of 16 bytes per directed edge, or about **167 MiB** here. A CSR or CSC adjacency needs roughly 8 bytes per edge plus row pointers; caching COO, CSR, and CSC can therefore approach **0.35–0.6 GiB** before allocator, per-relation, and DGL/Python overhead. Node features add 37.1 MiB.

Construction peak is much higher than final tensor payload because the current loader simultaneously holds a 5.87-million-row pandas table, Python strings/objects, per-relation tuple lists, generated reverse lists, and DGL tensors. A practical construction peak of **3–7 GiB** is credible and is consistent with the successful preflight on this 16 GiB machine. It should not be assumed that the final graph size equals peak memory.

## Model parameters

Exact parameter counts were obtained by instantiating the existing 214-relation, 100-to-100 modules without a graph or forward pass:

| Architecture | Parameters | float32 weights | Approx. weights + gradients + two Adam moments |
|---|---:|---:|---:|
| GCN | 4,322,800 | 16.5 MiB | 66 MiB |
| GraphSAGE | 8,602,800 | 32.8 MiB | 131 MiB |
| one-head GAT | 4,408,400 | 16.8 MiB | 67 MiB |

Parameters are not the dominant cost; graph indices, relation-wise outputs, saved activations, and message-passing workspace dominate.

## Forward and training estimates

DGL's GraphConv and mean GraphSAGE aggregate neighbor messages into node outputs; mean GraphSAGE also maintains self and neighbor linear transformations. [GraphConv documentation](https://www.dgl.ai/dgl_docs/en/2.1.x/generated/dgl.nn.pytorch.conv.GraphConv.html), [SAGEConv documentation](https://www.dgl.ai/dgl_docs/generated/dgl.nn.pytorch.conv.SAGEConv.html) GAT additionally computes and normalizes attention values per edge; DGL documents attention as an `E x heads x 1` tensor. [GATConv documentation](https://www.dgl.ai/dgl_docs/en/2.3.x/generated/dgl.nn.pytorch.conv.GATConv.html)

A dense `E x 100` float32 message tensor would be 4.08 GiB per copy. DGL's fused sparse kernels can avoid permanently materializing that entire tensor for GCN/SAGE, but relation-wise dispatch and autograd still require substantial temporary and saved state. GAT adds at least 41.8 MiB per scalar edge-attention array, with multiple pre-softmax, normalized, and gradient buffers possible.

Conservative planning ranges—not measured peaks—are:

| Architecture | Inference/forward working set | Training with backprop + Adam | Feasibility on this host |
|---|---:|---:|---|
| two-layer GCN | 1.5–3.5 GiB beyond loader objects | 4–8 GiB beyond loader objects | CPU plausible only after freeing construction intermediates; 4 GiB GPU unsafe |
| two-layer GraphSAGE | 2–4.5 GiB | 5–10 GiB | CPU borderline/plausible sequentially; 4 GiB GPU unsafe |
| two-layer one-head GAT | 3–6 GiB | 7–14+ GiB | High OOM risk on 16 GiB CPU; 4 GiB GPU not feasible full-batch |

These ranges are intentionally broad because DGL 2.2.1 backend format caching, relation scheduling, PyTorch allocator behavior, and autograd retention determine the actual peak. The corrected heterograph uses 214 separate relation modules, which increases relation-wise intermediate and launch overhead beyond a single homogeneous graph.

## Superseded pilot recommendation

The recommendations in this section are superseded and must not be used to change the established pilot or hardware.

Use the primary semantic configuration and run **GCN only**, on CPU, in one fresh process: seed 0, two layers, 100-dimensional float32 features, 500 epochs, validation every 10 epochs, Adam learning rate `0.005`, weight decay `5e-4`, and five training-only corrupted-disease negatives. First execute a single forward/backward resource canary while recording peak RSS; proceed only with adequate headroom. The minimum recommended host is 32 GiB CPU RAM, with 64 GiB preferred. Do not start GraphSAGE until a separate canary succeeds, and run it sequentially rather than concurrently.

Full-graph GAT is not feasible on the current 15.84 GiB RAM / 4 GiB GPU host with an acceptable safety margin. Use 64 GiB CPU RAM and preferably 12-16 GiB GPU VRAM, still subject to a measured forward/backward canary. Reducing a scorer or evaluation batch size is not a remedy for the encoder's full-graph attention allocation; a true minibatched/sampled GAT would be a different documented protocol.

## Superseded operational safeguards

The recommendations in this section are superseded historical planning notes, not current requirements.

- Do not launch the current three-model 500-epoch pilot on the 4 GiB GPU as a full-batch workload.
- After semantic filtering is implemented, first run a **forward-only, one-architecture resource canary** in a fresh process while recording peak resident RAM. Start with GCN, then GraphSAGE, then GAT.
- Ensure pandas frames and Python edge lists are released before model execution; serialize/reload the final graph if necessary to separate construction peak from training peak.
- Train architectures sequentially, not concurrently, and monitor process RSS/page-file use.
- For GAT, prefer a higher-memory machine or redesign to relation-aware sampling/minibatching only under a separately documented protocol; do not silently change the full-batch design.
- A machine with at least **32 GiB CPU RAM** is recommended for a safe pilot margin; **64 GiB** is preferable for GAT/debugging. A GPU target should have at least **12–16 GiB**, subject to an actual forward/backward canary.

The preceding conclusion is superseded. Based on the user's successful runs, resource feasibility is not a remaining pilot blocker. The seed-0 pilot should follow `CHAPTER6_CORRECTED_PROTOCOL.md` exactly, without changing models, graph construction, batching, training, or evaluation.
