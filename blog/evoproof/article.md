---
title: "Can AI Agents Improve Their Own GPU Kernel Verifier?"
description: "We built EvoProof to let AI agents improve the tools they use to verify GPU kernels. Here's what we learned from five FlashAttention-4 variants and one missing wait."
date: "December 30, 2026"
tags:
  - GPU Kernels
  - Formal Verification
  - AI Agents
  - PTX
---

## A bug that passed 50,000 tests

We ran a buggy GPU kernel 50,000 times on an H100. It passed every time.

Then we launched a second kernel on another CUDA stream. With the same input, 41 of 30,000 runs produced incorrect results. We were reproducing a bug in SGLang v0.5.10, where a kernel computes the starting offset for each of 32 experts and uses those offsets to write expert IDs. On all 41 bad runs, **every offset was correct** by the time we inspected it.

One warp could read an old offset just before another warp wrote the correct one. The update fixed the array. It did nothing for the stale copy already in a register. Running a second kernel made the bug easier to see. An AI agent reviewing this code could have spent its entire test budget getting the right answer.

<figure>
  <a href="figures/scatter.svg"><img src="figures/scatter.svg" alt="Warp 1 can read an old offset before warp 0 writes the correct value. Warp 1 then uses its stale copy to write past the output." /></a>
  <figcaption>Figure 1. One possible execution inferred from the PTX, the GPU assembly code the compiler generated. In our test, we filled the array with 10,624, the first index past the output. The correct offset for expert 1 was 128. We observed writes in the guard region. The SGLang team independently fixed the bug upstream.</figcaption>
</figure>

The interesting question for an agent reviewing a fix is whether it can now rule out that execution. Another 50,000 clean runs would put us right back where we started. A kernel verifier can take the compiled PTX and the launch conditions and try to prove that the write precedes every read that depends on it, across all executions the GPU memory model allows.

EvoProof is our research project on GPU kernel verification for AI agents. We give agents access to the source of its prover, the code that searches for proofs. When an agent works out a tricky step, it can teach the prover how to handle that step the next time around.

## The gap between a protocol and its implementation

Here's a problem we've spent a lot of time on in FlashAttention-4. In one forward kernel compiled for SM100, key and value tiles share a ring of twelve slots in shared memory. Each slot holds 16 KiB. Keeping the matrix multiply busy means fetching more tiles while earlier ones are still in use. Eventually the copy engine comes back around to a slot it has filled before.

The rule for reusing a slot fits in a sentence. By the time the producer starts overwriting a slot, every operation that used its previous contents must have finished reading them.

We can give each slot a token representing permission to overwrite it. The producer gives up that token to start a copy. Once the tile is ready, the consumer can use it for matrix multiplication. Only after the last read completes can the consumer return the token. The invariant we want is that whenever the producer holds the token, there are no outstanding reads of the slot. We can prove that by checking each transition of this little protocol without looking at a single instruction.

Then we open the PTX. Here are the destinations of four asynchronous copies in that kernel.

```ptx
[%r451+34816]    // line 390
[%r468+34816]    // line 451
[%r481+34816]    // line 493
[%r492+34816]    // line 527
```

The displacement is the same in all four. To see which slot the first copy will overwrite, follow `%r451` back a few lines.

```ptx
shl.b32  %r450, %r2538, 14;
add.s32  %r451, %r3, %r450;
```

There's our 16 KiB. Shifting left by 14 scales the index in `%r2538` by 16,384 bytes. If that index is 3, the copy starts three slots past the beginning of the ring at `%r3 + 34816`. We still have to establish which values the index can take on each trip through the loop and find every operation that might be using those bytes.

In the protocol we took the set of readers as given. In the PTX, even the list of readers is a claim we have to prove.

A matrix multiply can keep reading shared memory long after the issuing thread has moved on. And under the PTX weak memory model, seeing a wait before a copy leaves a crucial detail open. The wait has to cover the right use of the right slot. A signal from an earlier trip around the ring would do us no good.

Proving a synchronization protocol safe and proving that a particular piece of PTX implements it are two problems you can study independently. We've spent most of our time on the second. It's still the hardest part of building EvoProof.

## Designing a verifier for an AI agent

In principle, we could give an agent the PTX semantics and a safety theorem in Lean and ask it to write the whole proof. Think of the tokens it could spend tracing the four destination registers above, spelling out the argument for each copy, reading diagnostics, and trying again. We need automation. The choice of what to automate depends on who's doing the proving.

An engineer can spend hours going back and forth between CUDA and PTX to understand how a pipeline works. Turning the intuition that a slot is safe to reuse into an invariant precise enough to prove can take another afternoon. That's a good reason to build tools that infer invariants.

Our bet is that an agent trained on code and mathematical proofs may find reading the PTX and proposing that invariant quite natural. It might spend far more tokens applying the same idea across an unrolled loop. The step that takes a person the longest may be cheap for an agent. We're happy to leave a hard insight to the agent if that lets us automate the work it would otherwise repeat.

We care about the total number of tokens it takes to get a proof accepted, including failed attempts. If the agent can write a few lines of code to generate a detailed certificate for dozens of instructions, we're happy to have it do that. Checking the certificate takes computation, but it doesn't add a single instruction to the deployed kernel.

So what do we ask the agent to write? For the FlashAttention pipeline, the agent describes the handoff and states the invariant once. EvoProof generates the checks needed to show that the invariant holds initially and survives each step of the protocol. To connect those steps to the kernel, the agent identifies the threads and instructions that implement them.

Here's how the proof input describes the two sets of barriers in the FlashAttention kernel.

```json
[
  {"family": false, "kind": {"Mbar": {"count": 1}},
   "name": "KVF", "slots": 12},
  {"family": false, "kind": {"Mbar": {"count": 1}},
   "name": "KVE", "slots": 12}
]
```

Each slot has two directions of communication. The producer tells the consumer that the slot is full (`KVF`). The consumer tells the producer it's empty again (`KVE`). Look again at the copy on line 390. Alongside the destination we just worked out, it names a barrier at `[%r19+16]` to track completion. For a copy into slot 3, we need to show that the completion goes to the full barrier for slot 3, too.

The agent also supplies ordering certificates describing how synchronization orders the accesses. EvoProof validates those certificates against the code. Once we've described the handoff, we want the prover to do the work of checking each occurrence, including all four copies above.

## Where automation stops

Most of the synchronization patterns we encounter fit the existing automation. When the prover gets stuck, the agent can intervene in a single proof step and leave the rest to the prover.

One case comes up when the prover needs a lemma about how a kernel uses an atomic counter. Suppose eight readers each increment the counter to signal that they're done with a tile. The memory model tells us what an atomic increment guarantees. It takes a separate argument to show that eight increments mean eight different readers have finished. If we already know that only those readers can increment the counter, the agent can complete the counting argument by proving that the loop lets each reader reach the increment at most once per tile. We still have to check that every read is ordered before the overwrite.

Another case arises when the prover already has all the facts it needs but struggles to combine them. A fact that seems unrelated to the final goal may be just what the prover needs several steps into the argument. The agent can point out which premises to use at that step, then let the prover check the deduction and carry on. A single gap in the automation should cost the agent only the work of filling that gap.

## Teaching EvoProof to handle the next kernel

Sometimes the most useful thing an agent can do after filling a gap is to make sure nobody has to fill it again. In FlashAttention, the repetition started before we even ran the prover.

Remember the two JSON entries describing the full and empty barriers? They were the easy part. We also needed to say where each slot's permission starts and how the producer waits for each slot to come back at the end of the pipeline. Across the whole kernel, an early version of the input described 46 loops and contained 1,016 protocol invariants.

Working with coding agents, we built a small domain-specific language (DSL) in Python for writing EvoProof inputs. Here's the part of the FA4 generator that gives each slot's token to its empty barrier at startup.

```python
S = cfg.kv_slots
# ... declare the ring and its barriers ...
for s in range(S):
    g.init(tok("KV", slot=s), init_pool(ch("KVE", slot=s)))
```

To test the first version, we generated the entire file and compared it with the input we had been using. The two JSON structures matched down to the last invariant.

The more interesting test came with an FP8 kernel. It had **eleven slots**. Our first template still had loop IDs and tile sizes from the original kernel baked into it. We changed it to read loop IDs from the PTX and take the layout from the kernel configuration. The same DSL program then produced the eleven initial permissions and the eleven waits at the end of the pipeline. Nobody had to go through the proof input renumbering steps.

That saved us work writing down the protocol. We also changed EvoProof itself. To check a model, EvoProof asks for paths through it that collectively visit every event. Finding enough paths by hand gets particularly tedious when different lanes take different branches. An agent helped us add a command, `ptxcheck propose-witnesses`, that searches for paths covering events it hasn't reached yet and checks the paths it finds.

On the eleven-slot kernel, ten paths covered all 621 events in the model. The same command covered every modeled event on four other FA4 variants. That's a concrete piece of verification work we can now hand to the tool. Covering the events in a model still leaves us with the harder job of proving that the PTX follows it safely.

The agent can go further and edit the proof search itself. For instance, it can turn a hint about which premises to use into a rule for choosing them. That's where we want a firm boundary. We fix the kernel, the assumptions, the PTX semantics in Lean, and the safety theorem for the task. Whatever changes the agent makes to the prover, Lean still has to check a proof of that same theorem.

<figure>
  <a href="figures/proof-loop.svg"><img src="figures/proof-loop.svg" alt="The agent can add lemmas, select premises, and modify the prover. Lean checks the resulting proof against the fixed PTX semantics and the original safety goal." /></a>
  <figcaption>Figure 2. What can change during a proof attempt, and what stays fixed.</figcaption>
</figure>

We know the same code helped us check five different models. We still want to measure how many tokens it saves across kernels once we include the cost of building and maintaining it.

## Verifying FlashAttention-4

So far we've seen how to build a model of a FlashAttention kernel and check that its events are reachable. We also ran EvoProof on the original twelve-slot kernel to see whether the compiled PTX actually follows the protocol. The key and value pipeline we've been looking at accounts for one of eight groups of interactions in that check.

The verifier flagged a problem on the output side. In a strict check of the original PTX, EvoProof reported `KERNEL VIOLATION`. It identified four asynchronous loads from tensor memory (TMEM). The PTX didn't guarantee that all four would finish before another warp freed the memory.

It's the same question we asked about the twelve slots. How does the warp giving up the storage know that the last reader is done? Here the readers signal their arrival at a barrier. The warp that frees TMEM waits at that barrier first. What makes the finding surprising is what the readers do *before* they signal.

```ptx
// Original PTX, simplified. Arithmetic and stores are grouped.
tcgen05.ld ...;
tcgen05.ld ...;
tcgen05.ld ...;
tcgen05.ld ...;

// Compute with the loaded values and store the results.
...
bar.arrive 2, 288;  // Reader warp
```

By the time a thread reaches that barrier, it has already done arithmetic on the values it loaded. Surely the reads must be over by then?

The [PTX rules for register dependencies](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tcgen05-memory-consistency-model-canonical-sync-patterns-reg-dependency-same-thread) give the thread a guarantee it can use locally. Its arithmetic will see the loaded values. That guarantee doesn't establish the memory ordering we need across warps. We need to establish that the loads complete before the reader signals at the barrier.

We added one instruction immediately after the fourth load. It makes the thread wait for all four loads to complete before it signals at the barrier.

```diff
  tcgen05.ld ...;   // fourth load
+ tcgen05.wait::ld.sync.aligned;
```

With that change, the proof can use the wait to order the reads before the barrier and the barrier to order them before deallocation. This is a finding about the guarantees of the original PTX. We have no hardware failure to report for this kernel.

With that one-line fix, Lean checked the safety proof for the twelve-slot FlashAttention-4 kernel under the assumptions below.

| Step | Result |
|---|---|
| Patched PTX analyzed | 4,201 lines |
| Interaction groups | 8 of 8 |
| Lean modules checked | 3,946 of 3,946 |
| Safety theorem | Proved in Lean under stated assumptions |

Here's the theorem Lean checked, in simplified notation. Let `P` be the patched PTX, `L` a symbolic launch specification, and `A` the assumptions. For this kernel, the head dimension is fixed at 64, while `gridDim.x` can vary within the stated constraints.

```text
ClosedLeaves ⇒
  StaticSafety(P, L, A) ∧
  (∀ E ∈ AllowedExecutions(P, L, A), Safe(E))
```

`ClosedLeaves` collects the facts Lean takes as given. For this kernel, they include 28,300 solver results, 7,899 facts from the PTX executor, 1,405 checks that the protocol invariants hold initially, and 47 input assumptions.

One more premise helps explain why we need `StaticSafety`. Among other things, the static checks require that the assumptions can all hold at once. EvoProof checked this for a launch with one query, one key, one attention head, and a head dimension of 64. Without that check, contradictory assumptions could leave us with an empty set of allowed executions, making the safety claim trivially true.

The `∀` covers every execution prefix the formalized PTX memory model allows for any launch that meets the stated constraints. For the TMEM handoff, every read issued against that storage must complete before the warp frees it. Lean checked the argument from the stated premises to the safety theorem with no `sorry` placeholders.

For run 22b, we used scripts to rewrite parts of the generated proofs without changing the theorem statements. We also relied on Lean's native compiler for 116,661 checks via `native_decide`.

## A verifier that grows with its users

One thing I like about working on GPU kernels is how quickly a trick that looks ingenious the first time becomes something you see everywhere. Someone finds a better way to keep the tensor cores busy. Soon a dozen kernels are doing some variation of it, each with a slightly different arrangement of buffers, warps, and barriers.

I'd like the verification work to travel with the trick. When the next agent opens one of those kernels, it should be able to build on what another agent figured out about the first one, even if the two agents have never shared a conversation.

That's what we're building EvoProof for. We want a good idea about how to verify a kernel to spread as easily as a good idea about how to make it fast.

*EvoProof is still in development, and we expect to publish our first open-source release soon.*
