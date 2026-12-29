#pragma once
// engine/src/glimmer/glimmer_park_slots.hpp - Which conversation a prompt continues when conversations are parked
// (strata-glimmer, --park-conversations N).
//
// The solo path keeps the K/V of one conversation. With parked conversations the engine also keeps up to N finished
// conversations in host RAM, so a prompt that continues one of them does not read it again. This header is the
// bookkeeping: which parked conversation a prompt continues, when the live one is worth a copy before another
// overwrites its K/V, and which parked one gives way. The K/V bytes stay in the engine.
//
// Host-only C++17 header: no GPU runtime dependency.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::glimmer {

// A restored prefix shorter than this is not worth its copy from host RAM.
inline constexpr int kParkMinTokens = 64;

class ParkSlots {
public:
    // One parked conversation: its stream (the prompt and the reply, less the reply's last token, which was never
    // read), how long that prompt was, and where the K/V rings that only keep the newest tokens begin.
    struct Parked {
        std::vector<int32_t> tokens;
        int last_prompt_len = 0;
        int64_t swa_oldest = 0;
        int64_t draft_oldest = 0;
        int64_t draft_valid_from = 0;
        uint64_t used = 0;         // park_clock when it was parked or put back
    };

    // What the next prompt needs before it is read.
    struct Choice {
        int restore_slot = -1;     // the parked conversation to put back first (-1: none)
        int restore_tokens = 0;    // how many of its tokens the prompt starts with
        bool keep_live = false;    // the prompt overwrites K/V the live conversation needs: park it first
        int replace_slot = -1;     // keep_live: the slot its copy takes, when the prompt holds all of that parked one
    };

    ParkSlots() = default;
    explicit ParkSlots(int slots)
        : slots_(std::max(0, slots)), parked_(static_cast<std::size_t>(std::max(0, slots))) {}

    int capacity() const noexcept { return slots_; }

    bool valid(int slot) const noexcept {
        return slot >= 0 && slot < slots_ && !parked_[static_cast<std::size_t>(slot)].tokens.empty();
    }

    // Undefined for a slot that holds nothing.
    const Parked& at(int slot) const noexcept { return parked_[static_cast<std::size_t>(slot)]; }

    int count() const noexcept {
        int n = 0;
        for (const auto& p : parked_) n += p.tokens.empty() ? 0 : 1;
        return n;
    }

    // Does a parked slot hold `stream`, or more of the same conversation?
    bool holds(const std::vector<int32_t>& stream) const noexcept {
        if (stream.empty()) return false;
        for (const auto& p : parked_) {
            if (p.tokens.size() >= stream.size() &&
                std::equal(stream.begin(), stream.end(), p.tokens.begin())) {
                return true;
            }
        }
        return false;
    }

    // The slot holding an earlier copy of `stream` (its tokens start with the parked copy) - the previous turn
    // of that same conversation; replacing it evicts nothing another conversation uses.
    int own_slot(const std::vector<int32_t>& stream) const noexcept {
        if (stream.empty()) return -1;
        for (int s = 0; s < slots_; ++s) {
            if (!valid(s)) continue;
            const std::vector<int32_t>& t = parked_[static_cast<std::size_t>(s)].tokens;
            if (t.size() <= stream.size() && std::equal(t.begin(), t.end(), stream.begin())) return s;
        }
        return -1;
    }

    // `live` is the conversation the K/V cache holds now (nullptr or empty: none); `live_last_prompt_len` how long
    // the prompt of that conversation was (0: not known).
    Choice choose(const std::vector<int32_t>& prompt, const std::vector<int32_t>* live,
                  int live_last_prompt_len) const {
        Choice c;
        if (prompt.empty()) return c;
        const int live_common = (live && !live->empty()) ? common_prefix(prompt, *live) : 0;
        for (int s = 0; s < slots_; ++s) {
            if (!valid(s)) continue;
            const int m = common_prefix(prompt, parked_[static_cast<std::size_t>(s)].tokens);
            if (m > c.restore_tokens) {
                c.restore_slot = s;
                c.restore_tokens = m;
            }
        }
        // Too short to pay for its copy, or the live K/V already serves as much: nothing goes back.
        if (c.restore_tokens < kParkMinTokens || c.restore_tokens <= live_common) {
            c.restore_slot = -1;
            c.restore_tokens = 0;
        }
        if (live && !live->empty()) {
            // The live conversation loses K/V from the first token the prompt does not repeat. What it keeps when
            // the prompt repeats its own prompt (the last prompt token is always read again) is not worth a copy:
            // that is a request sent again, or the same history without the reply's thinking.
            const int kept = (live_last_prompt_len > 0) ? live_last_prompt_len : static_cast<int>(live->size());
            c.keep_live = static_cast<int>(live->size()) >= kParkMinTokens && live_common + 1 < kept &&
                          !holds(*live);
            if (c.keep_live && c.restore_slot >= 0 &&
                c.restore_tokens >= static_cast<int>(parked_[static_cast<std::size_t>(c.restore_slot)].tokens.size())) {
                // The prompt holds all of the parked conversation: once read, the live K/V replaces it.
                c.replace_slot = c.restore_slot;
            }
        }
        return c;
    }

    // The slot a new copy takes: `prefer` when that is a slot, else an empty one, else the one used longest ago.
    // `protect` is never taken (-1: none). -1: every other slot is protected, so nothing is parked.
    int place(int prefer, int protect) const noexcept {
        if (prefer >= 0 && prefer < slots_) return prefer;
        for (int s = 0; s < slots_; ++s) {
            if (!valid(s)) return s;
        }
        int best = -1;
        for (int s = 0; s < slots_; ++s) {
            if (s == protect) continue;
            if (best < 0 || parked_[static_cast<std::size_t>(s)].used < parked_[static_cast<std::size_t>(best)].used) {
                best = s;
            }
        }
        return best;
    }

    // Puts a copy in `slot` (whatever it held is gone; the caller counts that).
    void install(int slot, std::vector<int32_t>&& stream, int last_prompt_len, int64_t swa_oldest,
                 int64_t draft_oldest, int64_t draft_valid_from, uint64_t tick) {
        Parked& p = parked_[static_cast<std::size_t>(slot)];
        p.tokens = std::move(stream);
        p.last_prompt_len = last_prompt_len;
        p.swa_oldest = swa_oldest;
        p.draft_oldest = draft_oldest;
        p.draft_valid_from = draft_valid_from;
        p.used = tick;
    }

    void touch(int slot, uint64_t tick) noexcept { parked_[static_cast<std::size_t>(slot)].used = tick; }

    void drop(int slot) {
        Parked& p = parked_[static_cast<std::size_t>(slot)];
        p = Parked{};
    }

    // How many tokens two streams share from the start. Never the prompt's last token: it is always read, for its logits.
    static int common_prefix(const std::vector<int32_t>& prompt, const std::vector<int32_t>& held) noexcept {
        const int lim = std::min(static_cast<int>(prompt.size()) - 1, static_cast<int>(held.size()));
        int m = 0;
        while (m < lim && held[static_cast<std::size_t>(m)] == prompt[static_cast<std::size_t>(m)]) ++m;
        return m;
    }

private:
    int slots_ = 0;
    std::vector<Parked> parked_;
};

} // namespace strata::glimmer
