---
title: "Can AI Agents Improve Their Own GPU Kernel Verifier?"
description: "How AI agents can improve a GPU kernel verifier, and what EvoProof found when we checked FlashAttention-4."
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

Each slot has a pair of barriers. The consumer waits on `KVF` for the data to arrive. The producer waits on `KVE` before reusing the slot.

Earlier we showed only the destination of the copy on line 390. Here's a closer look at the same instruction, with the opcode and source operands abbreviated.

```ptx
cp.async.bulk.tensor.4d…
    [%r451+34816],  // where the data goes
    […],            // source tensor and coordinates
    [%r19+16],      // barrier updated on completion
    %rd134;
```

The agent identifies this instruction as the copy that fills a slot in the K/V ring. The prover then has to check that the two addresses agree on the slot every time the instruction runs. If `[%r451+34816]` points into slot 3, `[%r19+16]` must point to `KVF[3]`. Updating `KVF[4]` instead could let a consumer read slot 4 before its data arrives.

The agent also supplies ordering certificates that spell out which synchronization events put one memory access before another. EvoProof checks those certificates against the PTX for each of the four copies we saw earlier.

## Where automation stops

EvoProof handles most of the synchronization patterns we see automatically. When the prover gets stuck, we want the agent to be able to pick up at the exact step that failed and hand the rest of the proof back to the prover.

Take eight threads that each call `i = atomicAdd(&counter, 1)` once, then write to `out[i]`. The counter starts at zero, only these threads modify it, and each atomic operation's scope includes all eight threads. To show that no two threads write to the same element, the prover needs to know how the eight return values relate to one another.

If the prover gets stuck here, EvoProof lets the agent **state and prove its own lemma**. In this case, the agent can prove that the eight return values form a permutation of 0 through 7.

The proof uses the PTX memory model's axioms for atomic operations. In modification order on the counter, the first call reads 0 and writes 1, the second reads 1 and writes 2, and so on. Each call returns the old value. We don't know which thread gets 0, but we know exactly one does. The same holds for every other index through 7. The prover can now use the lemma to rule out two threads writing to the same element.

A small change to the kernel changes the lemma we want. Suppose each thread adds four and writes four consecutive elements starting at the index it gets back. Distinct starting indices alone wouldn't rule out overlap. Here the agent can prove that the eight starting indices are a permutation of 0, 4, 8, …, 28. And some kernels deliberately rely on wraparound. With an unsigned 32-bit counter initialized to `0xfffffffc` and an increment of one, it's the fifth call in modification order that returns zero.

The atomic operation has the same semantics in all three cases. The algorithm determines which property of the return values matters. That's why we want the agent to be able to introduce a lemma while working on a kernel, even if nobody anticipated that use of the counter when building the prover.

Sometimes the agent doesn't need to prove anything new. In the wraparound example, the prover may already know that the counter starts at `0xfffffffc` and that each of the four preceding calls adds one. If it fails to connect those facts to the fifth call, the agent can select them as premises for that step and let the prover do the arithmetic.

## Teaching EvoProof to handle the next kernel

We can't anticipate every way a kernel will use atomics. But once an agent has worked through a few kernels, it may notice that it keeps proving variations of the same lemma.

Consider the first two uses of the counter above. Both use `atomicAdd` to reserve a block of consecutive indices. One reserves a single index at a time, the other four. An agent could generalize the two proofs to any fixed block size and teach the prover to recognize this pattern. The prover would still have to check the conditions behind the argument, including that the counter can't wrap around during allocation.

The next kernel might reserve eight indices at a time. If the conditions hold, the prover could handle it without another hint. A kernel that deliberately relies on wraparound would still need a different argument. That's where the agent steps in again.

In FlashAttention-4, we saw a similar opportunity to turn repeated work into code even before proof search began.

Remember the two JSON entries describing the full and empty barriers? They were the easy part. We also needed to say where each slot's permission starts and how the producer waits for each slot to come back at the end of the pipeline. Across the whole kernel, an early version of the input described 46 loops and contained 1,016 protocol invariants.

A coding agent helped build a Python DSL for writing these inputs. Here's how the FA4 generator gives each slot's token to its empty barrier at startup.

```python
S = cfg.kv_slots
# ... declare the ring and its barriers ...
for s in range(S):
    g.init(tok("KV", slot=s), init_pool(ch("KVE", slot=s)))
```

To test the first version, we generated the entire file and compared it with the input we had been using. The two JSON structures matched down to the last invariant.

Then the agent tried the generator on an FP8 version of FA4 with eleven slots. Changing `kv_slots` took care of the loop above, but the template still had loop IDs and tile sizes from the original kernel baked into it. The agent changed the generator to read loop IDs from the PTX and the memory layout from the kernel configuration. The same DSL program now produced eleven initial permissions and eleven waits at the end of the pipeline. Nobody had to renumber the steps that followed.

The DSL made it easy to change the number of slots. Other inputs have to fit together in ways that are harder to capture in a template. Take the launch parameters. For FA4, the agent has to give EvoProof one concrete launch that satisfies all the assumptions at once. Even after picking the tensor dimensions, it still has to find buffer addresses that leave enough room for each tensor and keep the output clear of the inputs.

The agent can now ask `ptxcheck satgen` to find those values. The command turns the launch constraints into a query for Z3, then runs EvoProof's own checks on the proposed launch before writing it to the proof input. If the agent changes the layout, it can rerun the command instead of working out a new set of addresses by hand.

The agent can change any of these tools, including the prover itself. What stays fixed is the verification task. Before the agent starts, we fix the kernel, the assumptions, the PTX semantics in Lean, and the safety theorem. Whatever the agent changes, Lean still has to check a proof of that same theorem.

<figure>
  <a href="figures/proof-loop.svg"><img src="figures/proof-loop.svg" alt="The agent can add lemmas, select premises, and modify the prover. Lean checks the resulting proof against the fixed PTX semantics and the original safety goal." /></a>
  <figcaption>Figure 2. What can change during a proof attempt, and what stays fixed.</figcaption>
</figure>

The DSL already paid off when the slot count changed. What we want to measure next is how many kernels it takes to recover the tokens an agent spends building and maintaining a tool like this.

## Verifying FlashAttention-4

We put EvoProof to work on the original twelve-slot FA4 kernel. The K/V pipeline we've been following accounts for just one of the eight groups of interactions we checked against the compiled PTX.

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

The launch check we saw earlier is part of `StaticSafety`. If two assumptions contradict each other, no launch satisfies them both. A claim about every allowed execution would then be trivially true. One valid launch rules that out.

The `∀` covers every execution prefix the formalized PTX memory model allows for any launch that meets the stated constraints. For the TMEM handoff, every read issued against that storage must complete before the warp frees it. Lean checked the argument from the stated premises to the safety theorem with no `sorry` placeholders.

## A verifier that grows with its users

One thing I like about working on GPU kernels is how quickly a trick that looks ingenious the first time becomes something you see everywhere. Someone finds a better way to keep the tensor cores busy. Soon a dozen kernels are doing some variation of it, each with a slightly different arrangement of buffers, warps, and barriers.

I'd like the verification work to travel with the trick. When the next agent opens one of those kernels, it should be able to build on what another agent figured out about the first one, even if the two agents have never shared a conversation.

That's what we're building EvoProof for. We want a good idea about how to verify a kernel to spread as easily as a good idea about how to make it fast.

*EvoProof is still in development, and we expect to publish our first open-source release soon.*
