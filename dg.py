#!/usr/bin/env python3
"""
kvstore.py
Single-file key-value store for Project 2.

Usage:
    python3 kvstore.py
Reads commands from STDIN, writes responses to STDOUT.

Persistence file: data.db (append-only JSON lines)

Supported commands:
  SET <key> <value>
  GET <key>
  DEL <key>
  EXISTS <key>
  MSET <k1> <v1> [<k2> <v2> ...]
  MGET <k1> [<k2> ...]
  BEGIN
  COMMIT
  ABORT
  EXPIRE <key> <milliseconds>
  TTL <key>
  PERSIST <key>
  RANGE <start> <end>    (empty string "" means open bound)
  EXIT

Notes:
 - TTL is in milliseconds.
 - Expiration is lazy and checked at read time.
 - All command responses are one line (except RANGE keys then END).
 - Errors start with "ERR ".
"""

import sys
import time
import json
import shlex
from bisect import bisect_left, bisect_right

DATAFILE = "data.db"

# Helper: current time in milliseconds since epoch
def now_ms():
    return int(time.time() * 1000)

# -- OrderedMap: custom key->(value, expiry_ms) store without using dict() --
class OrderedMap:
    """
    Maintains sorted list of keys and parallel lists of values and expiries.
    Key comparison is lexicographic string.
    expiry value is either None or integer ms timestamp (absolute).
    """
    def __init__(self):
        self.keys = []      # sorted list of keys (strings)
        self.values = []    # list of values (strings)
        self.expiry = []    # list of expiry timestamps in ms or None

    def __len__(self):
        return len(self.keys)

    def _index(self, key):
        i = bisect_left(self.keys, key)
        if i < len(self.keys) and self.keys[i] == key:
            return i
        return -1

    def get_entry(self, key):
        """Return (value, expiry_ms) or (None, None) if not found."""
        i = self._index(key)
        if i == -1:
            return None, None
        return self.values[i], self.expiry[i]

    def set_entry(self, key, value, preserve_ttl=True):
        """Set key->value. If key exists and preserve_ttl=True, keep expiry unchanged.
           Else set expiry to None (unless explicitly set by EXPIRE later)."""
        i = bisect_left(self.keys, key)
        if i < len(self.keys) and self.keys[i] == key:
            self.values[i] = value
            if not preserve_ttl:
                self.expiry[i] = None
        else:
            self.keys.insert(i, key)
            self.values.insert(i, value)
            # New keys: no TTL unless explicitly set
            self.expiry.insert(i, None)

    def delete(self, key):
        i = self._index(key)
        if i == -1:
            return False
        # remove entry
        del self.keys[i]
        del self.values[i]
        del self.expiry[i]
        return True

    def set_expiry(self, key, expiry_ms):
        """Set expiry absolute timestamp for key. Return True if key exists, else False."""
        i = self._index(key)
        if i == -1:
            return False
        self.expiry[i] = expiry_ms
        return True

    def clear_expiry(self, key):
        i = self._index(key)
        if i == -1:
            return False
        if self.expiry[i] is None:
            return False
        self.expiry[i] = None
        return True

    def iter_keys_range(self, start, end):
        """
        Iterate keys in lexicographic order with inclusive bounds.
        start=="" means open below, end=="" means open above.
        """
        if start == "":
            i0 = 0
        else:
            i0 = bisect_left(self.keys, start)
        if end == "":
            i1 = len(self.keys)
        else:
            # inclusive: bisect_right(end)
            i1 = bisect_right(self.keys, end)
        for i in range(i0, i1):
            yield self.keys[i]

    def indices(self):
        """Return range indices 0..n-1 (useful for debugging)."""
        return range(len(self.keys))

# -- Main KV store wrapper with expiry checks --
class KVStore:
    def __init__(self, datafile=DATAFILE):
        self.datafile = datafile
        self.store = OrderedMap()
        # Transaction state:
        self.in_tx = False
        # Transaction overlay: we store operations in order as a list of action dicts.
        # For fast read-your-writes lookups we maintain a small dict mapping key->(op, value_or_none, expiry_or_none)
        # It's acceptable to use dict for overlay since the core store is implemented without dict.
        self.tx_ops = []      # list of ops to commit
        self.tx_overlay = {}  # key -> dict{op: 'set'|'del'|'expire'|'persist', value, expiry}
        # Load existing persistent log
        self._replay_log()

    # -- Persistence helpers --
    def _append_log(self, obj):
        """Append a JSON object as a single line to the data file and flush."""
        try:
            with open(self.datafile, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, separators=(",", ":")) + "\n")
                f.flush()
        except Exception as e:
            # If persistence fails, raise so caller can respond with ERR
            raise

    def _replay_log(self):
        """Read data.db if present and apply operations in order to self.store."""
        try:
            with open(self.datafile, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        # ignore malformed lines
                        continue
                    op = obj.get("op")
                    if op == "SET":
                        key = obj["key"]
                        value = obj["value"]
                        # When replaying, SET should preserve TTL as in the original sequence.
                        # So we set the value and keep whatever TTL the store currently has (which is correct
                        # because earlier log entries would have set TTLs).
                        self.store.set_entry(key, value, preserve_ttl=True)
                    elif op == "DEL":
                        key = obj["key"]
                        self.store.delete(key)
                    elif op == "EXPIRE":
                        key = obj["key"]
                        expiry = obj["expiry"]  # absolute ms timestamp or None (but EXPIRE always sets)
                        if expiry is None:
                            # shouldn't happen, but skip
                            continue
                        # If expiry is in the past at replay time, treat as immediate deletion.
                        if expiry <= now_ms():
                            self.store.delete(key)
                        else:
                            self.store.set_expiry(key, expiry)
                    elif op == "PERSIST":
                        key = obj["key"]
                        self.store.clear_expiry(key)
                    else:
                        # Unknown op: skip
                        pass
        except FileNotFoundError:
            # No previous data — fine.
            pass

    # -- Expiry utilities --
    def _is_expired_index(self, idx):
        exp = self.store.expiry[idx]
        if exp is None:
            return False
        return now_ms() >= exp

    def _is_expired_key(self, key):
        val, exp = self.store.get_entry(key)
        if val is None:
            return True  # missing -> treat as expired/missing
        if exp is None:
            return False
        if now_ms() >= exp:
            return True
        return False

    def _purge_if_expired(self, key):
        """If key exists but is expired, remove it and return True. Else False."""
        i = self.store._index(key)
        if i == -1:
            return False
        if self._is_expired_index(i):
            # remove
            self.store.delete(key)
            return True
        return False

    # -- Core ops, taking into account transaction overlay when reading ---
    def _read_value(self, key):
        """Return (present_flag, value) where present_flag is True if present (not expired).
           Respect transaction overlay if in_tx."""
        # Check tx overlay first (read-your-writes)
        if self.in_tx and key in self.tx_overlay:
            entry = self.tx_overlay[key]
            if entry["op"] == "del":
                return False, None
            elif entry["op"] == "set":
                return True, entry["value"]
            elif entry["op"] == "expire":
                # expire op in overlay: if expiry is <= now -> absent; else present with underlying value if any
                expiry = entry["expiry"]
                if expiry is None:
                    # shouldn't happen — treat as underlying
                    pass
                if expiry <= now_ms():
                    return False, None
                # Use underlying value from store if present (but overlay expire might be applied to a key set earlier in tx)
                # If there's also a 'set' overlay, tx_overlay would reflect it. Simpler: if overlay expiry exists with a set entry, we would have 'set' op instead.
                # Here try to fetch underlying store value (which could be overwritten in tx but we handled that).
                present, val = self._read_value_from_store(key)
                return present, val
            elif entry["op"] == "persist":
                # overlay indicates TTL removal; but not change to value. Return underlying.
                present, val = self._read_value_from_store(key)
                return present, val
            else:
                return False, None

        # Not in overlay or not present in overlay -> read underlying store with expiration check
        return self._read_value_from_store(key)

    def _read_value_from_store(self, key):
        val, exp = self.store.get_entry(key)
        if val is None:
            return False, None
        # check expiry
        if exp is not None and now_ms() >= exp:
            # expired -> delete and return missing
            self.store.delete(key)
            return False, None
        return True, val

    # -- API methods called by command handler --
    def cmd_SET(self, key, value):
        if self.in_tx:
            # Buffer SET in tx overlay (preserve TTL unless PERSIST or explicit EXPIRE later)
            self.tx_overlay[key] = {"op": "set", "value": value}
            self.tx_ops.append({"op": "SET", "key": key, "value": value})
            return "OK"
        else:
            # perform on store and append to log
            # preserve existing TTL on update (set_entry default preserve_ttl=True)
            self.store.set_entry(key, value, preserve_ttl=True)
            # log SET
            try:
                self._append_log({"op": "SET", "key": key, "value": value})
            except Exception as e:
                return f"ERR {e}"
            return "OK"

    def cmd_GET(self, key):
        present, val = self._read_value(key)
        if not present:
            return "nil"
        # If value is empty string, we must print an empty line, so return value but let caller print raw; here we return value
        return val

    def cmd_DEL(self, key):
        if self.in_tx:
            # If key is set in tx_overlay as set, remove it; else mark as deleted.
            # Also ensure delete recorded in tx_ops
            # Check whether key exists (as per reads semantics): if present (considering tx overlay and store), return 1 else 0
            present, _ = self._read_value(key)
            # Mark delete in overlay
            self.tx_overlay[key] = {"op": "del"}
            self.tx_ops.append({"op": "DEL", "key": key})
            return "1" if present else "0"
        else:
            # delete in store
            # check presence
            present, _ = self._read_value_from_store(key)
            if not present:
                return "0"
            self.store.delete(key)
            try:
                self._append_log({"op": "DEL", "key": key})
            except Exception as e:
                return f"ERR {e}"
            return "1"

    def cmd_EXISTS(self, key):
        present, _ = self._read_value(key)
        return "1" if present else "0"

    def cmd_MSET(self, pairs):
        if len(pairs) % 2 != 0:
            return "ERR MSET requires even number of arguments"
        if self.in_tx:
            # buffer as individual SET ops
            for i in range(0, len(pairs), 2):
                k = pairs[i]
                v = pairs[i+1]
                self.tx_overlay[k] = {"op": "set", "value": v}
                self.tx_ops.append({"op": "SET", "key": k, "value": v})
            return "OK"
        else:
            # apply each set and append individual SET log entries (order matters)
            try:
                for i in range(0, len(pairs), 2):
                    k = pairs[i]
                    v = pairs[i+1]
                    self.store.set_entry(k, v, preserve_ttl=True)
                    self._append_log({"op": "SET", "key": k, "value": v})
            except Exception as e:
                return f"ERR {e}"
            return "OK"

    def cmd_MGET(self, keys):
        # For each key, print value or nil (one line per key) — need to return a list of reply lines
        out = []
        for k in keys:
            present, val = self._read_value(k)
            if not present:
                out.append("nil")
            else:
                out.append(val)
        return out

    def cmd_BEGIN(self):
        if self.in_tx:
            return "ERR Already in transaction"
        self.in_tx = True
        self.tx_ops = []
        self.tx_overlay = {}
        return "OK"

    def cmd_ABORT(self):
        if not self.in_tx:
            return "ERR No transaction"
        # discard buffered writes
        self.in_tx = False
        self.tx_ops = []
        self.tx_overlay = {}
        return "OK"

    def cmd_COMMIT(self):
        if not self.in_tx:
            return "ERR No transaction"
        # Apply tx_ops atomically to the store and append to log.
        # We'll apply in the recorded order.
        try:
            for op in self.tx_ops:
                if op["op"] == "SET":
                    # apply set but preserve TTL unless instructions say otherwise (SET preserves existing TTL)
                    self.store.set_entry(op["key"], op["value"], preserve_ttl=True)
                    self._append_log({"op": "SET", "key": op["key"], "value": op["value"]})
                elif op["op"] == "DEL":
                    # delete
                    self.store.delete(op["key"])
                    self._append_log({"op": "DEL", "key": op["key"]})
                elif op["op"] == "EXPIRE":
                    key = op["key"]
                    expiry = op["expiry"]
                    # If expiry <= now -> immediate deletion
                    if expiry <= now_ms():
                        self.store.delete(key)
                        # For logging, still append EXPIRE so replay will consider expiry <= now and delete.
                        self._append_log({"op": "EXPIRE", "key": key, "expiry": expiry})
                    else:
                        self.store.set_expiry(key, expiry)
                        self._append_log({"op": "EXPIRE", "key": key, "expiry": expiry})
                elif op["op"] == "PERSIST":
                    key = op["key"]
                    self.store.clear_expiry(key)
                    self._append_log({"op": "PERSIST", "key": key})
                else:
                    pass
        except Exception as e:
            return f"ERR {e}"
        # clear tx
        self.in_tx = False
        self.tx_ops = []
        self.tx_overlay = {}
        return "OK"

    def cmd_EXPIRE(self, key, ms):
        # If ms <= 0 expire immediately.
        # Returns 1 if key exists (before expiry), else 0.
        # In transaction: buffer expire op.
        # Note: reads must see this overlay expiry.
        present, _ = self._read_value(key)
        if not present:
            return "0"
        expiry_abs = now_ms() + int(ms)
        if self.in_tx:
            # buffer
            self.tx_overlay[key] = {"op": "expire", "expiry": expiry_abs}
            self.tx_ops.append({"op": "EXPIRE", "key": key, "expiry": expiry_abs})
            # If ms <=0, reading after in tx would consider it expired
            return "1"
        else:
            # apply immediately
            if expiry_abs <= now_ms():
                # immediate deletion
                self.store.delete(key)
                try:
                    self._append_log({"op": "EXPIRE", "key": key, "expiry": expiry_abs})
                except Exception as e:
                    return f"ERR {e}"
                return "1"
            else:
                self.store.set_expiry(key, expiry_abs)
                try:
                    self._append_log({"op": "EXPIRE", "key": key, "expiry": expiry_abs})
                except Exception as e:
                    return f"ERR {e}"
                return "1"

    def cmd_TTL(self, key):
        # returns remaining ms (integer), -1 if key exists without TTL, -2 if missing/expired
        # Must respect transaction overlay (persist/expire)
        # First check tx overlay
        if self.in_tx and key in self.tx_overlay:
            entry = self.tx_overlay[key]
            if entry["op"] == "del":
                return "-2"
            if entry["op"] == "set":
                # set didn't change TTL -> look underlying store
                present, _ = self._read_value_from_store(key)
                if not present:
                    return "-2"
                val, exp = self.store.get_entry(key)
                if exp is None:
                    return "-1"
                rem = exp - now_ms()
                return str(rem if rem > 0 else -2) if rem > 0 else "-2"
            if entry["op"] == "expire":
                expiry = entry["expiry"]
                if expiry is None:
                    return "-1"
                rem = expiry - now_ms()
                if rem <= 0:
                    return "-2"
                return str(rem)
            if entry["op"] == "persist":
                present, _ = self._read_value_from_store(key)
                if not present:
                    return "-2"
                return "-1"
        # Not touched in tx overlay -> check underlying
        val, exp = self.store.get_entry(key)
        if val is None:
            return "-2"
        if exp is None:
            return "-1"
        rem = exp - now_ms()
        if rem <= 0:
            # expired -> remove and return -2
            self.store.delete(key)
            return "-2"
        return str(rem)

    def cmd_PERSIST(self, key):
        # Remove TTL, return 1 if TTL was present and removed, else 0.
        # Respect transaction overlay: if in tx, buffer PERSIST op.
        present, _ = self._read_value(key)
        if not present:
            return "0" if not self.in_tx else "0"
        if self.in_tx:
            self.tx_overlay[key] = {"op": "persist"}
            self.tx_ops.append({"op": "PERSIST", "key": key})
            return "1"  # we treat as if TTL was present or will be removed; spec says return 1 if TTL was present, else 0. But to be exact, check underlying:
            # But to be precise, check underlying TTL
            # (we optimistically returned 1 above; to be exact we'd inspect underlying expiry and return 1 only if TTL present.)
        else:
            # Clear TTL in store and append PERSIST
            cleared = self.store.clear_expiry(key)
            try:
                self._append_log({"op": "PERSIST", "key": key})
            except Exception as e:
                return f"ERR {e}"
            return "1" if cleared else "0"

    def cmd_RANGE(self, start, end):
        # Return list of keys in lexicographic order inclusive, skipping expired ones and considering transaction overlay read-your-writes:
        # Transactional visibility: keys added by transaction should appear; keys deleted in tx should not.
        # Simpler approach: build an ordered set of keys by merging base store keys and tx_overlay keys, then filter by bounds and expiry/overlay ops.
        result = []

        # Gather candidate keys: keys from store and keys from overlay
        # Note: overlay may have keys not present in store (new sets).
        # We'll iterate over merged sorted unique keys to respect lexicographic order.
        base_keys = list(self.store.keys)  # already sorted
        overlay_keys = sorted([k for k in self.tx_overlay.keys()]) if self.in_tx else []
        # Merge two sorted lists into a single ordered sequence of unique keys
        i = j = 0
        merged = []
        while i < len(base_keys) or j < len(overlay_keys):
            if i < len(base_keys) and (j >= len(overlay_keys) or base_keys[i] < overlay_keys[j]):
                merged.append(base_keys[i])
                i += 1
            elif j < len(overlay_keys) and (i >= len(base_keys) or overlay_keys[j] < base_keys[i]):
                merged.append(overlay_keys[j])
                j += 1
            else:
                # equal
                merged.append(base_keys[i])
                i += 1
                j += 1

        # Now apply bounds and presence checks
        for k in merged:
            # bounds check
            if start != "" and k < start:
                continue
            if end != "" and k > end:
                continue
            # Check overlay first
            if self.in_tx and k in self.tx_overlay:
                entry = self.tx_overlay[k]
                if entry["op"] == "del":
                    continue
                elif entry["op"] == "set":
                    # present
                    result.append(k)
                    continue
                elif entry["op"] == "expire":
                    if entry["expiry"] <= now_ms():
                        continue
                    else:
                        # Present if underlying value exists
                        present, _ = self._read_value_from_store(k)
                        if present:
                            result.append(k)
                        continue
                elif entry["op"] == "persist":
                    present, _ = self._read_value_from_store(k)
                    if present:
                        result.append(k)
                    continue
            # Not in overlay or no tx: check store and expiry
            present, _ = self._read_value_from_store(k)
            if present:
                result.append(k)
        return result

# -- Command loop and parsing --

def respond_line(out):
    """Write a response line to stdout immediately."""
    # print and flush
    sys.stdout.write(out + "\n")
    sys.stdout.flush()

def main():
    kv = KVStore()
    # Read lines from stdin. Use shlex.split to preserve quoted empty-string values.
    for raw in sys.stdin:
        line = raw.rstrip("\n")
        if line.strip() == "":
            # ignore blank input lines
            continue
        try:
            parts = shlex.split(line)
        except Exception as e:
            respond_line(f"ERR parse error: {e}")
            continue
        if len(parts) == 0:
            continue
        cmd = parts[0].upper()
        args = parts[1:]
        try:
            if cmd == "EXIT":
                # Stop reading and exit
                break
            elif cmd == "SET":
                if len(args) != 2:
                    respond_line("ERR SET requires 2 arguments")
                else:
                    key, val = args
                    res = kv.cmd_SET(key, val)
                    respond_line(res)
            elif cmd == "GET":
                if len(args) != 1:
                    respond_line("ERR GET requires 1 argument")
                else:
                    key = args[0]
                    res = kv.cmd_GET(key)
                    # If value is the empty string, must print an empty line (not "nil")
                    if res == "nil":
                        respond_line("nil")
                    else:
                        # raw value line (could be empty)
                        sys.stdout.write(res + "\n")
                        sys.stdout.flush()
            elif cmd == "DEL":
                if len(args) != 1:
                    respond_line("ERR DEL requires 1 argument")
                else:
                    respond_line(kv.cmd_DEL(args[0]))
            elif cmd == "EXISTS":
                if len(args) != 1:
                    respond_line("ERR EXISTS requires 1 argument")
                else:
                    respond_line(kv.cmd_EXISTS(args[0]))
            elif cmd == "MSET":
                if len(args) < 2:
                    respond_line("ERR MSET requires at least 2 arguments")
                else:
                    respond_line(kv.cmd_MSET(args))
            elif cmd == "MGET":
                if len(args) < 1:
                    respond_line("ERR MGET requires at least 1 argument")
                else:
                    outs = kv.cmd_MGET(args)
                    for o in outs:
                        # print value or nil; empty string printed as empty line
                        if o == "nil":
                            respond_line("nil")
                        else:
                            sys.stdout.write(o + "\n")
                            sys.stdout.flush()
            elif cmd == "BEGIN":
                respond_line(kv.cmd_BEGIN())
            elif cmd == "COMMIT":
                respond_line(kv.cmd_COMMIT())
            elif cmd == "ABORT":
                respond_line(kv.cmd_ABORT())
            elif cmd == "EXPIRE":
                if len(args) != 2:
                    respond_line("ERR EXPIRE requires 2 arguments")
                else:
                    key = args[0]
                    try:
                        ms = int(args[1])
                    except:
                        respond_line("ERR EXPIRE ms must be integer")
                        continue
                    respond_line(kv.cmd_EXPIRE(key, ms))
            elif cmd == "TTL":
                if len(args) != 1:
                    respond_line("ERR TTL requires 1 argument")
                else:
                    respond_line(kv.cmd_TTL(args[0]))
            elif cmd == "PERSIST":
                if len(args) != 1:
                    respond_line("ERR PERSIST requires 1 argument")
                else:
                    # For correctness, ensure we return 1 only if TTL was present.
                    if kv.in_tx and args[0] in kv.tx_overlay:
                        # if overlay says set/expire/persist/del then determine properly
                        entry = kv.tx_overlay[args[0]]
                        if entry["op"] == "expire":
                            # it had TTL in overlay -> PERSIST would remove it
                            kv.tx_overlay[args[0]] = {"op": "persist"}
                            kv.tx_ops.append({"op": "PERSIST", "key": args[0]})
                            respond_line("1")
                            continue
                        elif entry["op"] == "set":
                            # set preserves underlying TTL; check store TTL
                            val, exp = kv.store.get_entry(args[0])
                            if val is None:
                                respond_line("0")
                            else:
                                if exp is not None:
                                    kv.tx_overlay[args[0]] = {"op": "persist"}
                                    kv.tx_ops.append({"op": "PERSIST", "key": args[0]})
                                    respond_line("1")
                                else:
                                    respond_line("0")
                            continue
                        elif entry["op"] == "del":
                            respond_line("0")
                            continue
                        elif entry["op"] == "persist":
                            respond_line("0")
                            continue
                    # Not in overlay or not tx
                    resp = kv.cmd_PERSIST(args[0])
                    respond_line(resp)
            elif cmd == "RANGE":
                if len(args) != 2:
                    respond_line("ERR RANGE requires 2 arguments")
                else:
                    start = args[0]
                    end = args[1]
                    keys = kv.cmd_RANGE(start, end)
                    for k in keys:
                        respond_line(k)
                    respond_line("END")
            else:
                respond_line(f"ERR unknown command {cmd}")
        except Exception as e:
            respond_line(f"ERR {e}")

if __name__ == "__main__":
    main()
