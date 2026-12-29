"""Stable containment filtering and explicit same-frame part graphs."""
from collections import defaultdict
import numpy as np

MIN_CONTAINMENT = .90


def select_masks(masks, containment=MIN_CONTAINMENT):
    if not 0 < containment <= 1:
        raise ValueError("invalid containment threshold")
    kept, aliases = [], []
    areas = masks.sum(axis=(1, 2))
    # Divide overlap by the smaller mask area.
    for idx in sorted(range(len(masks)), key=lambda i: -int(areas[i])):
        mask = masks[idx]
        pixels = np.flatnonzero(mask)
        if not pixels.size:
            continue
        # Stable descending order puts larger masks and earlier ties first.
        for parent in kept:
            overlap = np.count_nonzero(masks[parent].ravel()[pixels])
            if overlap >= containment * pixels.size:
                aliases.append(dict(raw_id=idx+1, canonical_id=parent+1,
                                    reason='contained', coverage=overlap/pixels.size))
                break
        else:
            kept.append(idx)
    return sorted(kept), aliases


def merge_parts(frame, masks, selection, response):
    """Return {original root id: bool mask} and an audit of the source regions."""
    ids = [item['id'] for item in selection['detections']]
    if (masks.ndim != 3 or any(type(i) is not int or not 1 <= i <= len(masks) for i in ids)
            or len(set(ids)) != len(ids) or response['frame'] != frame):
        raise ValueError('Invalid source IDs, mask bank or frame')
    items = response['items']
    by_id = {item['mask_id']: item for item in items}
    if (len(items) != len(ids) or set(by_id) != set(ids)
            or any(type(item['mask_id']) is not int for item in items)):
        raise ValueError('Missing, unexpected or duplicate mask ID')
    parents = {}
    for i, item in by_id.items():
        if not isinstance(item['description'], str) or not item['description'].strip():
            raise ValueError(f'Missing description for #{i}')
        p = item['parent_mask_id']
        if item['relation'] == 'part_of':
            if type(p) is not int or p not in by_id or p == i:
                raise ValueError(f'Invalid part_of edge #{i} -> {p}')
            parents[i] = p
        elif p is not None:
            raise ValueError(f'Non-part_of relation with a parent for #{i}')
    groups = defaultdict(list)
    canonical = {}
    for i in ids:
        j, seen = i, set()
        while j in parents:
            if j in seen:
                raise ValueError(f'Cyclic part_of edges at #{j}')
            seen.add(j)
            j = parents[j]
        groups[j].append(i)
        canonical[i] = j
    aliases = [{**a, 'canonical_id': canonical[a['canonical_id']]} for a in selection.get('aliases', [])]
    aliases.extend(dict(raw_id=i, canonical_id=canonical[i], reason='part_of',
                        parent_mask_id=parents[i]) for i in ids if i in parents)
    merged, detections = {}, []
    for root in ids:
        if root not in groups:
            continue
        members = [root] + [i for i in groups[root] if i != root]
        union = np.zeros(masks.shape[1:], dtype=bool)
        for i in members:
            np.logical_or(union, masks[i-1], out=union)
        merged[root] = union
        sources = [dict(mask_id=i, description=by_id[i]['description'],
                        parent_mask_id=parents.get(i)) for i in members]
        detections.append(dict(id=root, source_ids=members, pixels=int(union.sum()),
                               description=by_id[root]['description'],
                               sources=sources))
    # In source text, #numbers refer to the original diagram, including absorbed parts.
    return merged, dict(frame=frame, detections=detections, aliases=aliases,
                        description_id_space='original_sam_ids')


def prepare_masks(kf, masks, response):
    """Return eligible union masks, their root metadata, and the complete audit."""
    if masks.dtype != np.bool_ or masks.ndim != 3 or min(masks.shape[1:]) <= 0:
        raise ValueError("expected boolean masks of shape (N,H,W)")
    frame = f"kf{kf:03}"
    if not isinstance(response, dict) or response.get("frame") != frame:
        raise ValueError(f"{frame}: frame mismatch")
    items = response.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{frame}: expected a list of annotations")
    for item in items:
        if (not isinstance(item, dict) or type(item.get("mask_id")) is not int
                or item.get("semantic_layer") not in (
                    "object", "structure", "facility", "transient", "artifact", "unknown")
                or item.get("extent") not in ("whole", "partial", "part", "unknown", "mixed", "unclear")
                or item.get("relation") not in ("none", "part_of")
                or "parent_mask_id" not in item
                or any(not isinstance(item.get(x), str) or not item[x].strip()
                       for x in ("name", "description"))):
            raise ValueError(f"{frame}: invalid semantic item")
    kept, aliases = select_masks(masks)
    selection = dict(detections=[dict(id=i+1) for i in kept], aliases=aliases)
    merged, info = merge_parts(frame, masks, selection, response)
    by_id = {row["mask_id"]: row for row in items}

    def eligible(row):
        return (row["semantic_layer"] == "object" and row["extent"] in ("whole", "partial")
                and row["relation"] == "none")

    roots = [by_id[i] for i in merged if eligible(by_id[i])]
    audit = dict(kf=kf, raw=len(masks), kept=len(kept), roots=len(merged),
                 aliases=info["aliases"],
                 groups={str(r["id"]): r["source_ids"] for r in info["detections"]})
    return {row["mask_id"]: merged[row["mask_id"]] for row in roots}, roots, audit
