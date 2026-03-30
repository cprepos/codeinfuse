# Codeinfuse Selection Parameter Changes

## What Changed

Modified `codeinfuse` MCP tool to accept a `selection` parameter, eliminating the need for a separate `extract_code_context` call.

### Files Modified

1. **fsq_codebase/mcp_server.py** (lines 265-321, 326-353)
   - Added `selection: int = 0` parameter to `codeinfuse()` method
   - When `selection=0`: returns numbered list (original behavior)
   - When `selection=N`: returns full context for result N directly
   - Updated tool schema to include `selection` parameter

2. **CLAUDE.md** (lines 95-117)
   - Updated workflow docs to reflect 2-step process

## New Workflow

```
# Step 1: Search (no selection)
codeinfuse(query="triton kernel") → returns numbered list

# Step 2: After user picks via AskUserQuestion
codeinfuse(query="triton kernel", selection=3) → returns full context
```

## Old Workflow (now deprecated)

```
codeinfuse(query) → list
AskUserQuestion → user picks
extract_code_context(entity_id=...) → context  # EXTRA STEP REMOVED
```

## Testing

```bash
# Verify parameter exists
python -c "from fsq_codebase.mcp_server import MCPServer; s = MCPServer(); t = [x for x in s.get_tools() if x['name']=='codeinfuse'][0]; print('selection' in t['inputSchema']['properties'])"
# Should print: True
```

## If It Doesn't Work

### Issue: Selection parameter not recognized
- Check `fsq_codebase/mcp_server.py` line 268 has `selection: int = 0`
- Check tool schema (line 341-345) includes selection property

### Issue: Context not returned on selection
- Check lines 289-300 handle `if selection > 0:` case
- Verify `extract_context()` is called with correct entity_id

### Rollback
To revert to old behavior, restore from git:
```bash
git checkout HEAD -- fsq_codebase/mcp_server.py CLAUDE.md
```

## Key Code Snippet

```python
def codeinfuse(self, query: str, selection: int = 0, ...):
    results = self.search(query, top_k=top_k)

    if selection > 0:
        # Return context directly
        selected = results[selection - 1]
        return self.extract_context(entity_id=selected["id"], ...)

    # Return numbered list for picking
    return formatted_list
```
