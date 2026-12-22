# Semantics of Routing Declarations

Two point-to-point streams can share a channel if their paths are disjoint.
Where their paths share a PE, the programmer must [order the transfers](#channel-reuse)
so that the first receiver finishes before the next sender starts.

## Strict Local Order

The *strict local order* strengthens the local order.

!!! abstract "Definition: Strict Local Order"
    We say $S_2$ follows $S_1$ in strict local order and write $S_1 \succ S_2$ if $S_1 \leadsto S_2$
    and additionally, $S_1$ does not follow $S_2$ in any execution path.

??? example "Example: For-Loops and Strict Local Order"
    This differs from the local order in the case of loops. For example:
    ```rust
    // S_1
    a[0] = 0;
    for i in [0:10] {
        // S_2
        a[i] = b[i];
        // S_3
        c[i] = a[i] + 1;
    }
    ```
    We have $S_1 \succ S_2$ and $S_1 \succ S_3$.
    However, $S_3$ does not follow $S_2$ in strict local 
    order because it is in a loop, so sometimes $S_2$ follows $S_3$.


## Strict Happens-Before Relation

We define a strict happens-before relation on statement-PE pairs that stengthens the happens-before relation.
It is used to define the semantics of routing declarations
and for the lowering of routing declarations.

!!! abstract "Definition: Strict Happens-Before Relation"
    If all instances of a statement $S_1$ complete at PE $(i_1, j_1)$ 
    before the first instance of a statement $S_2$ starts at PE $(i_2, j_2)$, 
    then we say that $S_1$ *strictly happens-before* $S_2$ and write $S_1, (i_1, j_1) \longmapsto S_2, (i_2, j_2)$.

We may characterize the relation constructively, similar to the happens-before relation:

!!! abstract "Lemma: Strict Happens-Before Relation"
    We have that $S_1, (i_1, j_1) \longmapsto S_2, (i_2, j_2)$ if *any* of the following hold:

    1. **Strict Local Order**: $S_1 \succ S_2$ are in strict local order.
    2. **Receive completion implies send completion**:
       $S_1$ is a `send` statement **outside of a loop**, and $S_2$ is the `await` statement of the corresponding `receive` 
       forming the stream edge from $(S_1, (i_1, j_1))$ to $(S_2, (i_2, j_2))$.
    
    3. **Propagation through stream edges**: 
       There exists a stream edge from some $S_3, (i_1, j_1)$ to $S_4, (i_2, j_2)$ for which:
    
        - $S_1, (i_1, j_1) \longmapsto S_3, (i_1, j_1)$ and 
        - $S_4 \succ S_2$ in strict local order.
    
    4. **Transitivity**: There is a $S_3, (i_3, j_3)$ where $S_1, (i_1, j_1) \longmapsto S_3, (i_3, j_3)$ and $S_3, (i_3, j_3) \longmapsto S_2, (i_2, j_2)$.


## The Routing Graph

The routing graph of a phase is a directed graph that describes how data is routed between PEs.
Note that the routing graph is defined in terms of the PE coordinates, so
its size grows with the size of the PE grid. It serves as a formal model for defining
the semantics, but should not be constructed explicitly.

Recall that stream edges are pairs of [send](../spatial#streaming-data-with-send) 
and [receive](../spatial#receiving-streaming-data-with-receive) operations that are matched across PEs.
Stream edges must not cross [phases](../spatial#phases), that is, a stream edge must be entirely contained within a phase.

The routing graph contains the following nodes $V$, edges $E$, and paths $P$:

- Each PE is a node in the graph.
- Consider each stream edge from PE $(x_1, y_1)$ to PE $(x_2, x_2)$ going through stream $F$ on channel $C$ through PE `hops` $[(dx_1, dy_1), (dx_2, dy_2), \dotsc , (dx_n, dy_n)]$.
We add an edge from $(x_1+dx_i, y_1+dy_i)$ to $(x_1+dx_{i+1}, y_1+dy_{i+1})$ for each $i$ in $0, \dotsc, n$.
where we use the convention that $dx_0 = dy_0 = 0$.
- Moreover, we add the resulting path $(x_1, y_1), \dotsc, (x_1+dx_i, y_1+dy_i), ..., (x_2, y_2)$ to the list of paths $P$
and record the stream $F$, channel $C$, and corresponding stream edge.

??? example "Example: Two-phase reduction"
    In the first phase, PEs 1 and 3 send west to PEs 0 and 2, respectively.
    In the second phase, PE 2 sends its partial sum to PE 0 through PE 1.
    PE 2 waits for its own receive from PE 3, but it can start sending while PE 0
    is still receiving from PE 1. The second phase therefore uses a different channel.

    ```rust
    // Each PE starts with K values in a.
    place i16 i, i16 j in [0:4, 0] {
        f32[K] a
    }
    
    phase {
      dataflow i32 i, i32 j in [0:4, 0] {
        stream<f32> hop1 = relative_stream(-1, 0) {
          hops = [(-1, 0)],
          channel = 0
        };
      }
      compute i32 i, i32 j in [1:4:2, 0] {
        await send(a, hop1)
      }
      compute i32 i, i32 j in [0:4:2, 0] {
        await foreach i32 k, f32 x in [0:K], receive(hop1) {
          a[k] = a[k] + x
        }
      }
    }

    phase {
      dataflow i32 i, i32 j in [0:4, 0] {
        stream<f32> hop2 = relative_stream(-2, 0) {
          hops = [(-1, 0), (-1, 0)],
          channel = 1
        }
      }

      compute i32 i, i32 j in [2, 0] {
        await send(a, hop2)
      }

      compute i32 i, i32 j in [0, 0] {
        await foreach i32 k, f32 x in [0:K], receive(hop2) {
          a[k] = a[k] + x
        }
      }

    }
    ```

## Undefined Behavior

One transfer *empties before* another if the first receive completes before the
second send begins. This is an instance of [strict happens-before](#strict-happens-before-relation).

!!! abstract "Definition: Empties-Before of Stream Edges"
    We say that a stream edge $(S_1, (i_1, j_1), S_2, (i_2, j_2))$
    empties-before stream edge $(S_3, (i_3, j_3), S_4, (i_4, j_4))$
    and write $(S_1, (i_1, j_1), S_2, (i_2, j_2)) \mapsto (S_3, (i_3, j_3), S_4, (i_4, j_4))$
    if $S_2, (i_2, j_2) \longmapsto S_3, (i_3, j_3)$.

!!! danger "Undefined behavior: Concurrent channel use"
    If two point-to-point streams use the same channel and their paths share a PE,
    one stream edge must empty before the other. Otherwise, the behavior is undefined.
    The programmer must establish this order. Successful compilation does not guarantee it.

## Channel Reuse

A stream's *epoch* on a PE runs from its first local use until its explicit or
implicit [close](spatial.md#closing-streams-with-close). A channel can have only
one route configuration on that PE during an epoch.

When reusing a channel for a different stream, consider every PE shared by the
two paths, including senders, receivers and intermediate routers.

1. **End the local use.** On each shared PE, the first stream's epoch must end
   before the second stream takes over the channel.
2. **Order the transfers.** In every permitted execution, the first receiver must
   finish consuming the last value before the second sender starts sending.
   This requirement also applies when the streams belong to different phases.

If the first receiver is the next sender, it can establish this order locally by
awaiting the entire receive before closing the first stream and sending on the
second. When those operations occur on different PEs, the program needs a
dependency between them.

### Example: Two sends from the same PE

PE `(0, 0)` sends an array `a` of `K` floats east to `(1, 0)` and then south to
`(0, 1)`. Both streams use channel 0. Only the sender belongs to both paths.

**Incorrect — only the local uses are ordered.** The sender can reuse its
buffer after the first `send` completes. The east neighbor may still be waiting
for data when the south send starts.

```rust
// Sender (0, 0)
await send(a, east)
await east.close()
await send(a, south)
```

Closing `east` at the east neighbor as well does not tell the sender when that
receive finished. Moving the south send to the next phase has the same problem:
each PE enters the next phase independently.

**Correct — the sender waits for the receiver.** The return stream `drained`
carries a single acknowledgment west on channel 1. Both PEs declare a local
`f32` variable `ack`.

```rust
// In the dataflow block
stream<f32, 1> drained = relative_stream(-1, 0) { hops = auto, channel = 1 }
```

```rust
// East neighbor (1, 0)
await receive(a, east)
await east.close()
ack = 1.0
await send(ack, drained)
```

```rust
// Sender (0, 0)
await send(a, east)
await east.close()
await receive(ack, drained)
await send(a, south)
```

The east neighbor can send the reply only after receiving all `K` values.
The sender waits for that reply before sending south. Sending the reply early
would break this guarantee. So would starting an asynchronous receive for the
reply and waiting for it only after sending south.

Any dependency that guarantees the same order suffices, including one through
other PEs. If the transfers can proceed independently, assigning `south` a
different channel avoids the need for a reply.

Repeated sends on the *same* stream follow the
[stream synchronization rules](spatial.md#streaming-data-with-send). The point-to-point rule above
does not cover multicast.

## Lowering to Cerebras WSE

How epochs, switch positions, control wavelets, shift bundling, and counter filters are realized on
the Cerebras Wafer-Scale Engine is described in [Routing Semantics on Cerebras WSE](routing_wse.md).
