/* Decode a complete token sequence against a model's GGUF vocabulary only. */
#include "llama.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 5 || ggml_backend_load(argv[2]) == NULL) return 2;
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], params);
    if (model == NULL) return 3;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int outcome = 4;
    for (int i = 3; i < argc; ++i) {
        char *end;
        errno = 0;
        long parsed = strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end || parsed < 0 || parsed >= llama_vocab_n_tokens(vocab)) break;
        llama_token token = (llama_token) parsed;
        if (llama_vocab_is_eog(vocab, token)) {
            if (i == argc - 1) outcome = 0;
            break;
        }
        char piece[4096];
        int count = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (count < 0 || fwrite(piece, 1, (size_t) count, stdout) != (size_t) count) break;
    }
    llama_model_free(model);
    return outcome;
}
