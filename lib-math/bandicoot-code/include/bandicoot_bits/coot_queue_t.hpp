// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 Marcus Edel (http://www.kurg.org)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ------------------------------------------------------------------------



// Backend-agnostic execution-context handle, the queue/stream counterpart of
// dev_mem_t. Currently used only by the MAGMA. The Vulkan backend runs everything
// on a single queue, so it has no member here.
struct coot_queue_t
  {
  cl_command_queue cl_queue;
  };
