import MLXModelCache

/// Preserve the MLXMedia API while the standalone audio package uses the same lease manager.
public typealias ModelManager<Key: Hashable & Sendable, Model: Sendable> =
    MLXModelCache.ModelManager<Key, Model>
