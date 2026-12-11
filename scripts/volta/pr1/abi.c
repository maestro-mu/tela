#include <h3/engine.h>
#include <stdio.h>

int main(void) {
  if (h3_abi_version() != 5 || h3_inputs_bytes() != sizeof(h3_inputs) ||
      h3_outputs_bytes() != sizeof(h3_outputs) ||
      h3_progress_event_bytes() != sizeof(h3_progress_event) ||
      h3_output_spec_bytes() != sizeof(h3_output_spec)) return 1;
  printf("abi=%d inputs=%zu outputs=%zu progress=%zu spec=%zu\n", h3_abi_version(),
         sizeof(h3_inputs), sizeof(h3_outputs), sizeof(h3_progress_event), sizeof(h3_output_spec));
  return 0;
}
