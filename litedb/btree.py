"""B+-tree index.

A B+-tree is the read-optimised half of LiteDB. All user data lives in the
leaves; internal nodes hold only separator keys, so a node holds more fan-out
per cache line and lookups touch O(log_m n) nodes. Leaves are chained left to
right, which turns a range scan into one descent plus a linked-list walk
instead of a full in-order traversal.

Invariants (checked by :meth:`BPlusTree.validate`, exercised in the tests):

* every leaf is at the same depth
* a non-root node holds between ``ceil(order/2) - 1`` and ``order - 1`` keys
* the root holds at least one key unless the tree is empty
* keys are sorted inside every node, and ``separator[i]`` is <= every key in
  ``child[i + 1]`` and > every key in ``child[i]``

Keys may be any comparable Python object. The storage engine feeds it
``(user_key, -sequence)`` tuples so that a single tree holds every version of
every key, newest first (see :mod:`litedb.mvcc`).
"""

from bisect import bisect_left, bisect_right

_MISSING = object()


class _Node:
    __slots__ = ("keys",)

    def __init__(self):
        self.keys = []


class _Leaf(_Node):
    __slots__ = ("values", "next", "prev")

    leaf = True

    def __init__(self):
        super().__init__()
        self.values = []
        self.next = None
        self.prev = None


class _Internal(_Node):
    __slots__ = ("children",)

    leaf = False

    def __init__(self):
        super().__init__()
        self.children = []


class BPlusTree:
    """An in-memory B+-tree supporting O(log n) point reads, writes and deletes.

    ``order`` is the maximum number of children an internal node may hold; a
    node therefore stores at most ``order - 1`` keys. Order 3 (a 2-3 tree) makes
    splits and merges happen constantly, which is exactly what the tests want;
    the engine defaults to a much wider node.
    """

    def __init__(self, order=64):
        if order < 3:
            raise ValueError("order must be >= 3")
        self.order = order
        self.max_keys = order - 1
        self.min_keys = (order + 1) // 2 - 1
        self.root = _Leaf()
        self._first_leaf = self.root
        self._size = 0
        self._pending_added = False
        # Counters that make the structural work visible in stats()/benchmarks.
        self.splits = 0
        self.merges = 0
        self.borrows = 0

    # ------------------------------------------------------------------ reads

    def __len__(self):
        return self._size

    def __contains__(self, key):
        return self.get(key, _MISSING) is not _MISSING

    def get(self, key, default=None):
        """Return the value stored under ``key`` in O(log n)."""
        leaf = self._find_leaf(key)
        i = bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            return leaf.values[i]
        return default

    def search(self, key):
        """Membership test, kept as a separate name for readability."""
        return key in self

    def _find_leaf(self, key):
        node = self.root
        while not node.leaf:
            node = node.children[bisect_right(node.keys, key)]
        return node

    def items(self):
        """Iterate over every ``(key, value)`` pair in ascending key order."""
        leaf = self._first_leaf
        while leaf is not None:
            yield from zip(leaf.keys, leaf.values)
            leaf = leaf.next

    def __iter__(self):
        for key, _ in self.items():
            yield key

    def range(self, start=None, end=None, inclusive_end=False):
        """Yield pairs with ``start <= key < end`` (or ``<= end``).

        Costs one descent plus a walk along the leaf chain, so scanning k
        entries is O(log n + k) rather than O(n).
        """
        leaf = self._first_leaf if start is None else self._find_leaf(start)
        i = 0 if start is None else bisect_left(leaf.keys, start)
        while leaf is not None:
            keys = leaf.keys
            while i < len(keys):
                key = keys[i]
                if end is not None:
                    if key > end or (key == end and not inclusive_end):
                        return
                yield key, leaf.values[i]
                i += 1
            leaf = leaf.next
            i = 0

    def min_key(self):
        leaf = self._first_leaf
        return leaf.keys[0] if leaf.keys else None

    def max_key(self):
        node = self.root
        while not node.leaf:
            node = node.children[-1]
        return node.keys[-1] if node.keys else None

    @property
    def height(self):
        node, h = self.root, 1
        while not node.leaf:
            node = node.children[0]
            h += 1
        return h

    # ----------------------------------------------------------------- writes

    def insert(self, key, value):
        """Insert or overwrite ``key``. Returns True if a new key was added."""
        split = self._insert(self.root, key, value)
        added = self._pending_added
        if split is not None:
            sep, right = split
            new_root = _Internal()
            new_root.keys = [sep]
            new_root.children = [self.root, right]
            self.root = new_root
        if added:
            self._size += 1
        return added

    __setitem__ = insert

    def __getitem__(self, key):
        value = self.get(key, _MISSING)
        if value is _MISSING:
            raise KeyError(key)
        return value

    def _insert(self, node, key, value):
        """Insert into the subtree at ``node``; return ``(sep, new_node)`` on split."""
        if node.leaf:
            i = bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.values[i] = value          # upsert, no structural change
                self._pending_added = False
                return None
            node.keys.insert(i, key)
            node.values.insert(i, value)
            self._pending_added = True
            if len(node.keys) > self.max_keys:
                return self._split_leaf(node)
            return None

        i = bisect_right(node.keys, key)
        split = self._insert(node.children[i], key, value)
        if split is None:
            return None
        sep, new_child = split
        node.keys.insert(i, sep)
        node.children.insert(i + 1, new_child)
        if len(node.keys) > self.max_keys:
            return self._split_internal(node)
        return None

    def _split_leaf(self, leaf):
        """Halve an overfull leaf; the right leaf's first key is copied up."""
        self.splits += 1
        mid = (len(leaf.keys) + 1) // 2
        right = _Leaf()
        right.keys = leaf.keys[mid:]
        right.values = leaf.values[mid:]
        del leaf.keys[mid:]
        del leaf.values[mid:]

        right.next = leaf.next
        right.prev = leaf
        if leaf.next is not None:
            leaf.next.prev = right
        leaf.next = right
        return right.keys[0], right

    def _split_internal(self, node):
        """Halve an overfull internal node; the median key moves up."""
        self.splits += 1
        mid = len(node.keys) // 2
        sep = node.keys[mid]
        right = _Internal()
        right.keys = node.keys[mid + 1:]
        right.children = node.children[mid + 1:]
        del node.keys[mid:]
        del node.children[mid + 1:]
        return sep, right

    def delete(self, key):
        """Remove ``key``. Returns True if it was present."""
        removed = self._delete(self.root, key)
        if not removed:
            return False
        self._size -= 1
        if not self.root.leaf and len(self.root.keys) == 0:
            self.root = self.root.children[0]   # tree got one level shorter
        return True

    __delitem__ = delete

    def _delete(self, node, key):
        if node.leaf:
            i = bisect_left(node.keys, key)
            if i >= len(node.keys) or node.keys[i] != key:
                return False
            node.keys.pop(i)
            node.values.pop(i)
            return True

        i = bisect_right(node.keys, key)
        child = node.children[i]
        removed = self._delete(child, key)
        if removed and len(child.keys) < self.min_keys:
            self._rebalance(node, i)
        return removed

    def _rebalance(self, parent, i):
        """Restore the minimum-occupancy invariant for ``parent.children[i]``."""
        child = parent.children[i]
        left = parent.children[i - 1] if i > 0 else None
        right = parent.children[i + 1] if i + 1 < len(parent.children) else None

        if left is not None and len(left.keys) > self.min_keys:
            self._borrow_from_left(parent, i, child, left)
        elif right is not None and len(right.keys) > self.min_keys:
            self._borrow_from_right(parent, i, child, right)
        elif left is not None:
            self._merge(parent, i - 1)
        else:
            self._merge(parent, i)

    def _borrow_from_left(self, parent, i, child, left):
        self.borrows += 1
        if child.leaf:
            child.keys.insert(0, left.keys.pop())
            child.values.insert(0, left.values.pop())
            parent.keys[i - 1] = child.keys[0]
        else:
            child.keys.insert(0, parent.keys[i - 1])
            parent.keys[i - 1] = left.keys.pop()
            child.children.insert(0, left.children.pop())

    def _borrow_from_right(self, parent, i, child, right):
        self.borrows += 1
        if child.leaf:
            child.keys.append(right.keys.pop(0))
            child.values.append(right.values.pop(0))
            parent.keys[i] = right.keys[0]
        else:
            child.keys.append(parent.keys[i])
            parent.keys[i] = right.keys.pop(0)
            child.children.append(right.children.pop(0))

    def _merge(self, parent, i):
        """Fold ``children[i + 1]`` into ``children[i]`` and drop separator ``i``."""
        self.merges += 1
        left = parent.children[i]
        right = parent.children[i + 1]
        if left.leaf:
            left.keys.extend(right.keys)
            left.values.extend(right.values)
            left.next = right.next
            if right.next is not None:
                right.next.prev = left
        else:
            left.keys.append(parent.keys[i])
            left.keys.extend(right.keys)
            left.children.extend(right.children)
        parent.keys.pop(i)
        parent.children.pop(i + 1)

    def clear(self):
        self.root = _Leaf()
        self._first_leaf = self.root
        self._size = 0

    # ------------------------------------------------------------ diagnostics

    def stats(self):
        internal = leaves = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            if node.leaf:
                leaves += 1
            else:
                internal += 1
                stack.extend(node.children)
        return {
            "order": self.order,
            "size": self._size,
            "height": self.height,
            "leaf_nodes": leaves,
            "internal_nodes": internal,
            "splits": self.splits,
            "merges": self.merges,
            "borrows": self.borrows,
        }

    def validate(self):
        """Raise AssertionError if any B+-tree invariant is broken."""
        depths = set()
        self._validate(self.root, None, None, 0, depths, is_root=True)
        assert len(depths) <= 1, "leaves at differing depths: %s" % sorted(depths)

        # The leaf chain must visit every key, in order, exactly once.
        keys = [k for k, _ in self.items()]
        assert keys == sorted(keys), "leaf chain is out of order"
        assert len(keys) == self._size, (
            "leaf chain has %d keys, size says %d" % (len(keys), self._size))

        leaf, back = self._first_leaf, None
        while leaf is not None:
            assert leaf.prev is back, "leaf back-pointer is broken"
            back, leaf = leaf, leaf.next
        return True

    def _validate(self, node, low, high, depth, depths, is_root=False):
        assert node.keys == sorted(node.keys), "keys unsorted within a node"
        assert len(set(node.keys)) == len(node.keys), "duplicate key within a node"
        if node.keys:
            if low is not None:
                assert node.keys[0] >= low, "key below the subtree lower bound"
            if high is not None:
                assert node.keys[-1] < high, "key above the subtree upper bound"
        if not is_root:
            assert len(node.keys) >= self.min_keys, (
                "underfull node: %d keys < min %d" % (len(node.keys), self.min_keys))
        assert len(node.keys) <= self.max_keys, (
            "overfull node: %d keys > max %d" % (len(node.keys), self.max_keys))

        if node.leaf:
            assert len(node.keys) == len(node.values), "key/value length mismatch"
            depths.add(depth)
            return

        assert len(node.children) == len(node.keys) + 1, "child count != keys + 1"
        if not is_root:
            assert len(node.children) >= 2, "internal node with a single child"
        bounds = [low] + list(node.keys) + [high]
        for idx, child in enumerate(node.children):
            self._validate(child, bounds[idx], bounds[idx + 1], depth + 1, depths)


# ``BTree`` is kept as an alias: a B+-tree is the leaf-linked member of the
# B-tree family, and the shorter name reads better at call sites.
BTree = BPlusTree
