// The two nodes of ours in front of the classified gathers' work graph (`src/render/workgraph.rs`).
//
// The title gathers the light of its fog with one compute program for each class of tile, 32 of them, one indirect dispatch each, of which
// most find no tile of their class in a frame: the card still starts and ends every one. As a work graph the 32 are one dispatch, and the
// classes without tiles cost a read of their count.
//
// * `GatherLauncher` is the entry. One group of 32 threads, one for each dispatch of the batch: each reads the engine's three numbers of
//   groups, and where there are any, says so to `GatherExpander`.
// * `GatherExpander` runs once for every group in x of such a class and hands the node of the class a record with the group's number.
// * The nodes of the classes (`GatherClass[0..31]`) are the programs themselves, of the player's own pack, each made a node when the game
//   starts (`src/render/workgraph_dxil.rs`). None of them is in this file or in the executable.
//
// A record of a class is one word: the group in x in its low half. The high half is free for a program that is told more than its group
// (a group that does two of the engine's, as `src/render/parts.rs` has them, would take its bit there); no program is told anything by it
// today, and every class is given the flags 0.
//
// Compile (Windows SDK 10.0.26100, with dxil.dll beside dxc.exe so the result is signed):
//   dxc -T lib_6_8 -O3 -Qstrip_reflect -Fo wg_gather_classified_launcher.dxil wg_gather_classified_launcher.hlsl

#define NUM_GATHER_CLASSES 32
#define GATHER_FLAG_TAIL_PAIRED 1u

// What all nodes share: the batch (space 3) and the four views every program of the pack may read (t252 to t255, space 1). What a class
// binds besides is in its own local root signature.
GlobalRootSignature GatherClassifiedGRS = {
    "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), "
    "RootConstants(num32BitConstants=4, b0, space=3), "
    "SRV(t0, space=3), "
    "SRV(t1, space=3), "
    "UAV(u0, space=3), "
    "DescriptorTable(SRV(t252, numDescriptors=4, space=1, flags=DATA_VOLATILE | DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS))"
};

cbuffer GatherPassParams : register(b0, space3) {
    uint g_num_dispatches;   // How many dispatches the batch has in g_classDescs (1 to 32).
    uint g_enable_stats;     // 1: count into g_stats what was run and what was passed by (to measure; else 0).
    uint g_reserved0;
    uint g_reserved1;
};

struct GatherClassDesc {
    uint class_idx;          // Which of the 32: the node GatherClass[class_idx] and the row class_idx of the local root arguments.
    uint args_byte_offset;   // Where in g_indirectBase the engine wrote the three numbers of groups (a multiple of 4).
    uint flags;              // Bit 0: GATHER_FLAG_TAIL_PAIRED.
    uint reserved;
};

ByteAddressBuffer                 g_indirectBase : register(t0, space3);
StructuredBuffer<GatherClassDesc> g_classDescs   : register(t1, space3);
RWByteAddressBuffer               g_stats        : register(u0, space3);

struct GatherLaunchRec {
    uint first_idx;
    uint count;
};

struct GatherExpandRec {
    uint3 grid : SV_DispatchGrid;
    uint  class_idx;
    uint  upper16;
    uint  base_gx;
};

struct WgGroupRec {
    uint packed_id_gx;
};

// The entry: one thread for each dispatch of the batch.
[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeID("GatherLauncher")]
[NodeDispatchGrid(1, 1, 1)]
[numthreads(32, 1, 1)]
void GatherLauncher(
    DispatchNodeInputRecord<GatherLaunchRec> inputData,
    [MaxRecords(64)] [NodeID("GatherExpander")] NodeOutput<GatherExpandRec> expOut,
    uint gtid : SV_GroupIndex)
{
    GatherLaunchRec launch = inputData.Get();
    uint idx = launch.first_idx + gtid;
    bool in_range = (gtid < launch.count) && (idx < g_num_dispatches);

    uint out_count = 0u;
    uint class_idx = 0u;
    uint flags = 0u;
    uint gx_total = 0u;
    uint paired_groups = 0u;
    bool has_odd_tail = false;

    if (in_range) {
        GatherClassDesc d = g_classDescs[idx];
        if (d.class_idx < (uint)NUM_GATHER_CLASSES) {
            uint3 args = g_indirectBase.Load3(d.args_byte_offset);
            // (A dispatch with a nought among its numbers runs nothing, here as there.)
            if (args.x > 0u && args.y > 0u && args.z > 0u) {
                class_idx = d.class_idx;
                flags = d.flags;
                // More than that Direct3D does not run in a row.
                gx_total = min(args.x, 65535u);
                if ((flags & GATHER_FLAG_TAIL_PAIRED) != 0u) {
                    paired_groups = gx_total >> 1u;
                    has_odd_tail = (gx_total & 1u) != 0u;
                    out_count = (paired_groups > 0u ? 1u : 0u) + (has_odd_tail ? 1u : 0u);
                } else {
                    out_count = 1u;
                }
                if (g_enable_stats != 0u) {
                    g_stats.InterlockedAdd(0u, 1u);               // classes with tiles
                    g_stats.InterlockedAdd(8u, gx_total);         // their groups
                    g_stats.InterlockedAdd(12u, out_count);       // records for the expander
                }
            } else {
                if (g_enable_stats != 0u) {
                    g_stats.InterlockedAdd(4u, 1u);               // classes without tiles
                }
            }
        }
    }

    ThreadNodeOutputRecords<GatherExpandRec> outRec = expOut.GetThreadNodeOutputRecords(out_count);
    if (out_count > 0u) {
        if ((flags & GATHER_FLAG_TAIL_PAIRED) != 0u) {
            // Groups of two with the bit that says so, and the one left over without it, from its own number on.
            uint slot = 0u;
            if (paired_groups > 0u) {
                outRec.Get(slot).grid      = uint3(paired_groups, 1u, 1u);
                outRec.Get(slot).class_idx = class_idx;
                outRec.Get(slot).upper16   = 0x8000u;
                outRec.Get(slot).base_gx   = 0u;
                slot += 1u;
            }
            if (has_odd_tail) {
                outRec.Get(slot).grid      = uint3(1u, 1u, 1u);
                outRec.Get(slot).class_idx = class_idx;
                outRec.Get(slot).upper16   = 0x0000u;
                outRec.Get(slot).base_gx   = gx_total - 1u;
            }
        } else {
            outRec.Get(0).grid      = uint3(gx_total, 1u, 1u);
            outRec.Get(0).class_idx = class_idx;
            outRec.Get(0).upper16   = class_idx;
            outRec.Get(0).base_gx   = 0u;
        }
    }
    outRec.OutputComplete();
}

// One group for each group of a class: its number, for the node of the class.
[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeID("GatherExpander")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[numthreads(1, 1, 1)]
void GatherExpander(
    DispatchNodeInputRecord<GatherExpandRec> inputData,
    [MaxRecords(1)] [NodeID("GatherClass")] [NodeArraySize(NUM_GATHER_CLASSES)] [AllowSparseNodes] NodeOutputArray<WgGroupRec> classes,
    uint3 gid : SV_GroupID)
{
    GatherExpandRec e = inputData.Get();
    uint gx = e.base_gx + gid.x;
    GroupNodeOutputRecords<WgGroupRec> outRec = classes[e.class_idx].GetGroupNodeOutputRecords(1u);
    outRec.Get().packed_id_gx = (e.upper16 << 16u) | (gx & 0xffffu);
    outRec.OutputComplete();
}
