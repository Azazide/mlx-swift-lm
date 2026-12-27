import Foundation

/// LRU cache with caller-supplied resident byte estimates. Active operations hold leases.
public actor ModelManager<Key: Hashable & Sendable, Model: Sendable> {
    public enum Failure: Error { case insufficientBudget, alreadyLoading, inconsistentEstimate }

    private struct Entry {
        let model: Model
        let bytes: Int
        var users: Int
        var lastUse: UInt64
    }

    public let budget: Int
    public private(set) var reservedBytes = 0
    private var entries: [Key: Entry] = [:]
    private var loading = Set<Key>()
    private var clock: UInt64 = 0

    public init(budget: Int) {
        self.budget = max(0, budget)
    }

    @discardableResult
    public func unload(_ key: Key) -> Bool {
        guard let entry = entries[key], entry.users == 0 else { return false }
        reservedBytes -= entry.bytes
        entries[key] = nil
        return true
    }

    public func unloadUnusedModels() {
        for key in Array(entries.keys) { unload(key) }
    }

    /// The loader observes task cancellation. Do not retain the model beyond the operation.
    public func withModel<Result: Sendable>(
        _ key: Key, estimatedBytes bytes: Int,
        load: @Sendable () async throws -> Model,
        perform: @Sendable (Model) async throws -> Result
    ) async throws -> Result {
        try Task.checkCancellation()
        guard bytes > 0, bytes <= budget else { throw Failure.insufficientBudget }
        if let entry = entries[key] {
            guard entry.bytes == bytes else { throw Failure.inconsistentEstimate }
        } else {
            guard loading.insert(key).inserted else { throw Failure.alreadyLoading }
            defer { loading.remove(key) }
            while reservedBytes > budget - bytes {
                guard
                    let oldest = entries.filter({ $0.value.users == 0 })
                        .min(by: { $0.value.lastUse < $1.value.lastUse })?.key
                else { throw Failure.insufficientBudget }
                unload(oldest)
            }
            reservedBytes += bytes
            do {
                let model = try await load()
                try Task.checkCancellation()
                entries[key] = Entry(model: model, bytes: bytes, users: 0, lastUse: clock)
            } catch {
                reservedBytes -= bytes
                throw error
            }
        }
        guard let model = entries[key]?.model else { throw Failure.insufficientBudget }
        entries[key]?.users += 1
        defer {
            clock &+= 1
            entries[key]?.lastUse = clock
            entries[key]?.users -= 1
        }
        return try await perform(model)
    }
}
