/*
 * Copyright 2021 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef LYRA_PACKET_H_
#define LYRA_PACKET_H_

#include <algorithm>
#include <bitset>
#include <climits>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "absl/memory/memory.h"
#include "absl/types/span.h"
#include "glog/logging.h"  // IWYU pragma: keep
#include "lyra/packet_interface.h"

namespace chromemedia {
namespace codec {

// This class provides a stateful, user-friendly way to construct and interact
// with the packet that will be sent over the wire.
template <int MaxNumPacketBits>
class Packet : public PacketInterface {
 public:
  static std::unique_ptr<Packet<MaxNumPacketBits>> Create(
      int num_header_bits, int num_quantized_bits) {
    if (num_header_bits + num_quantized_bits > MaxNumPacketBits) {
      LOG(ERROR) << "The sum of header bits (" << num_header_bits
                 << ") and quantized bits (" << num_quantized_bits
                 << ") has to be lower than the maximum packet bits ("
                 << MaxNumPacketBits << ").";
      return nullptr;
    }

    return absl::WrapUnique(
        new Packet<MaxNumPacketBits>(num_header_bits, num_quantized_bits));
  }

  std::vector<uint8_t> PackQuantized(
      const std::string& quantized_string) override {
    const int packet_size = PacketSize();
    std::vector<uint8_t> byte_array(packet_size, 0);
    if (packet_size == 0) {
      // Validate characters matching std::bitset<MaxNumPacketBits> semantics.
      const size_t check_len = std::min(quantized_string.size(),
                                        static_cast<size_t>(MaxNumPacketBits));
      for (size_t i = 0; i < check_len; ++i) {
        if (static_cast<unsigned char>(quantized_string[i] - '0') > 1u) {
          throw std::invalid_argument("Invalid bit character in packet.");
        }
      }
      return byte_array;
    }

    // Fast path: standard Lyra case where quantized_string has exact length
    // num_quantized_bits_.
    if (quantized_string.size() == static_cast<size_t>(num_quantized_bits_)) {
      const char* src = quantized_string.data();
      uint8_t* dst = byte_array.data();
      int b = num_header_bits_ / CHAR_BIT;
      const int header_rem = num_header_bits_ % CHAR_BIT;
      int k = 0;
      unsigned bad = 0;

      if (header_rem != 0 && k < num_quantized_bits_) {
        unsigned acc = 0;
        for (int bit_in_byte = header_rem;
             bit_in_byte < CHAR_BIT && k < num_quantized_bits_;
             ++bit_in_byte, ++k) {
          const unsigned bit = static_cast<unsigned char>(src[k] - '0');
          bad |= bit;
          acc |= bit << (CHAR_BIT - 1 - bit_in_byte);
        }
        dst[b++] = static_cast<uint8_t>(acc);
      }

      while (k + CHAR_BIT <= num_quantized_bits_) {
        const unsigned c0 = static_cast<unsigned char>(src[k] - '0');
        const unsigned c1 = static_cast<unsigned char>(src[k + 1] - '0');
        const unsigned c2 = static_cast<unsigned char>(src[k + 2] - '0');
        const unsigned c3 = static_cast<unsigned char>(src[k + 3] - '0');
        const unsigned c4 = static_cast<unsigned char>(src[k + 4] - '0');
        const unsigned c5 = static_cast<unsigned char>(src[k + 5] - '0');
        const unsigned c6 = static_cast<unsigned char>(src[k + 6] - '0');
        const unsigned c7 = static_cast<unsigned char>(src[k + 7] - '0');
        bad |= (c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7);
        dst[b++] =
            static_cast<uint8_t>((c0 << 7) | (c1 << 6) | (c2 << 5) | (c3 << 4) |
                                 (c4 << 3) | (c5 << 2) | (c6 << 1) | c7);
        k += CHAR_BIT;
      }

      if (k < num_quantized_bits_) {
        unsigned acc = 0;
        for (int bit_in_byte = 0; k < num_quantized_bits_; ++bit_in_byte, ++k) {
          const unsigned bit = static_cast<unsigned char>(src[k] - '0');
          bad |= bit;
          acc |= bit << (CHAR_BIT - 1 - bit_in_byte);
        }
        dst[b] = static_cast<uint8_t>(acc);
      }

      if (bad > 1u) {
        throw std::invalid_argument("Invalid bit character in packet.");
      }
      return byte_array;
    }

    // Fallback for non-standard string lengths (left-padded or truncated to
    // match std::bitset<MaxNumPacketBits>(quantized_string) exactly).
    const std::bitset<MaxNumPacketBits> quantized_features(quantized_string);
    return Pack(quantized_features);
  }

  std::optional<std::string> UnpackPacket(
      const absl::Span<const uint8_t> packet) override {
    const int packet_size = PacketSize();
    if (packet.length() != static_cast<size_t>(packet_size)) {
      LOG(ERROR) << "Packet of unexpected length: " << packet.length();
      return std::nullopt;
    }
    std::string result(num_quantized_bits_, '0');
    if (num_quantized_bits_ == 0) {
      return result;
    }

    const uint8_t* src = packet.data();
    char* dst = &result[0];
    int b = num_header_bits_ / CHAR_BIT;
    const int header_rem = num_header_bits_ % CHAR_BIT;
    int k = 0;

    if (header_rem != 0) {
      const uint8_t byte = src[b++];
      for (int bit_in_byte = header_rem;
           bit_in_byte < CHAR_BIT && k < num_quantized_bits_;
           ++bit_in_byte, ++k) {
        dst[k] = static_cast<char>(
            '0' + ((byte >> (CHAR_BIT - 1 - bit_in_byte)) & 1));
      }
    }

    while (k + CHAR_BIT <= num_quantized_bits_) {
      const uint8_t byte = src[b++];
      dst[k] = static_cast<char>('0' + ((byte >> 7) & 1));
      dst[k + 1] = static_cast<char>('0' + ((byte >> 6) & 1));
      dst[k + 2] = static_cast<char>('0' + ((byte >> 5) & 1));
      dst[k + 3] = static_cast<char>('0' + ((byte >> 4) & 1));
      dst[k + 4] = static_cast<char>('0' + ((byte >> 3) & 1));
      dst[k + 5] = static_cast<char>('0' + ((byte >> 2) & 1));
      dst[k + 6] = static_cast<char>('0' + ((byte >> 1) & 1));
      dst[k + 7] = static_cast<char>('0' + (byte & 1));
      k += CHAR_BIT;
    }

    if (k < num_quantized_bits_) {
      const uint8_t byte = src[b];
      for (int bit_in_byte = 0; k < num_quantized_bits_; ++bit_in_byte, ++k) {
        dst[k] = static_cast<char>(
            '0' + ((byte >> (CHAR_BIT - 1 - bit_in_byte)) & 1));
      }
    }
    return result;
  }

  int PacketSize() const override {
    const int total_bits = num_quantized_bits_ + num_header_bits_;
    return (total_bits + CHAR_BIT - 1) / CHAR_BIT;
  }

 private:
  Packet(int num_header_bits, int num_quantized_bits)
      : num_header_bits_(num_header_bits),
        num_quantized_bits_(num_quantized_bits) {}

  // Creates a vector of bytes containing a header of variable bits with the
  // quantized data following directly after. For example:
  //  +--------+--------+---------+
  //  |  ||    |        |  ||     |
  //  +--------+--------+---------+
  //   ^           ^           ^
  //   |           |           |
  // Header   Quantized     Extra Space
  std::vector<uint8_t> Pack(
      const std::bitset<MaxNumPacketBits>& quantized_features) {
    const int total_num_packet_bits = num_header_bits_ + num_quantized_bits_;
    const std::bitset<MaxNumPacketBits> kByteMask(0b11111111);
    int right_shift_amount = total_num_packet_bits - CHAR_BIT;

    std::bitset<MaxNumPacketBits> packet_bits =
        GeneratePacketBits(quantized_features);
    std::vector<uint8_t> byte_array(PacketSize());

    // Shift the quantized bits into their proper byte in byte_array. The
    // leftmost bits of quantized will occupy byte_array.at(num_header_bits_)
    // after the header.
    for (auto& packet_byte : byte_array) {
      std::bitset<MaxNumPacketBits> shifted_bits;
      if (right_shift_amount >= 0) {
        shifted_bits = packet_bits >> right_shift_amount;
      } else {
        // When the quantized bits do not take up the entire last byte, shift
        // the bits so they take up the upper part of the last byte.
        shifted_bits = packet_bits << -right_shift_amount;
      }
      // Mask off bits at index 8 or greater to avoid errors when casting.
      shifted_bits &= kByteMask;
      packet_byte = static_cast<uint8_t>(shifted_bits.to_ulong());
      right_shift_amount -= CHAR_BIT;
    }

    return byte_array;
  }

  // Combine header and quantized features into a bitset.
  std::bitset<MaxNumPacketBits> GeneratePacketBits(
      const std::bitset<MaxNumPacketBits>& quantized_features) {
    std::bitset<MaxNumPacketBits> packet_bits = SetHeader();

    packet_bits |= quantized_features;

    return packet_bits;
  }

  // Includes space for MaxNumPacketBits so can be or'ed at end.
  std::bitset<MaxNumPacketBits> SetHeader() {
    std::bitset<MaxNumPacketBits> header;
    // Must update if adding new header sections.
    int unused_bits = num_header_bits_;
    // For each entry in the header, subtract the number of bits from the
    // unused_bits, get the bits, or it with header and the shift by the number
    // of bits of the next entry.
    header <<= (unused_bits + num_quantized_bits_);
    return header;
  }

  const int num_header_bits_;
  const int num_quantized_bits_;
};

}  // namespace codec
}  // namespace chromemedia

#endif  // LYRA_PACKET_H_
