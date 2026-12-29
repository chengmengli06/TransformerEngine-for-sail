#pragma once

// Right-align the header before the first token. The leading padding
// aligns token rows and the backward packet stride without transmitting it.
constexpr int kContiguousPacketAlignment = 512;
constexpr int kContiguousHeaderBytes = 16;
constexpr int kContiguousHeaderOffset = kContiguousPacketAlignment - kContiguousHeaderBytes;
