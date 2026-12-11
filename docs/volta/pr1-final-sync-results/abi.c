#include <h3/engine.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  if (h3_abi_version()!=H3_ABI_VERSION ||
      h3_inputs_bytes()!=sizeof(h3_inputs) || h3_outputs_bytes()!=sizeof(h3_outputs) ||
      h3_output_spec_bytes()!=sizeof(h3_output_spec) || h3_progress_event_bytes()!=sizeof(h3_progress_event) ||
      h3_picture_bytes()!=sizeof(h3_picture) || h3_video_bytes()!=sizeof(h3_video) ||
      h3_audio_ref_bytes()!=sizeof(h3_audio_ref)) return 1;
  if (!h3_get_audio_latent(NULL,NULL,NULL,NULL,NULL) || !strstr(h3_error(NULL),"must not be NULL")) return 2;
  printf("{\"abi\":%u,\"inputs\":%zu,\"outputs\":%zu,\"output_spec\":%zu,\"progress\":%zu,\"picture\":%zu,\"video\":%zu,\"audio_ref\":%zu}\n",
         h3_abi_version(),sizeof(h3_inputs),sizeof(h3_outputs),sizeof(h3_output_spec),
         sizeof(h3_progress_event),sizeof(h3_picture),sizeof(h3_video),sizeof(h3_audio_ref));
  return 0;
}
