/* LDPC_TIME.C - Neal の prprp 復号をメモリ上で回し，復号部分だけの時間を測る．
 *
 * Radford M. Neal の LDPC-codes（third_party/LDPC-codes）の decode.c と同じ手順で，
 * 尤度比の計算，prprp_decode，check を 1 ブロックずつ行う．
 * 受信語の読み込み，結果の書き出し，プロセス起動は計測区間に含めない．
 * 元のソースは変更せず，そのオブジェクトファイルとリンクする．
 *
 * 使い方:
 *   ldpc_time pchk-file received-file eps max-iter batch-size warmup-blocks
 *             decoded-out stats-out
 *
 * max-iter が正なら検査を満たした時点で止まり，負なら絶対値回だけ必ず反復する．
 * eps = 0 は decode の channel_parse が拒否するが，ここでは尤度比をそのまま計算する．
 */

#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "alloc.h"
#include "mod2sparse.h"
#include "mod2dense.h"
#include "mod2convert.h"
#include "rcode.h"
#include "check.h"
#include "dec.h"

static long long now_ns(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int read_received(const char *path, int n, int **out)
{
  FILE *f = fopen(path, "r");
  int cap = 1024, count = 0, i, c;
  int *data;
  if (f == NULL)
  { fprintf(stderr, "Can't open received file %s\n", path);
    exit(1);
  }
  data = chk_alloc(cap * n, sizeof *data);
  for (;;)
  { if (count == cap)
    { int *bigger;
      cap *= 2;
      bigger = chk_alloc(cap * n, sizeof *bigger);
      memcpy(bigger, data, (size_t)count * n * sizeof *data);
      free(data);
      data = bigger;
    }
    for (i = 0; i < n; i++)
    { c = fscanf(f, "%1d", &data[count * n + i]);
      if (c == EOF)
      { if (i > 0)
        { fprintf(stderr, "Short block at end of received file\n");
          exit(1);
        }
        fclose(f);
        *out = data;
        return count;
      }
      if (c < 1 || (data[count * n + i] != 0 && data[count * n + i] != 1))
      { fprintf(stderr, "Received file is garbled\n");
        exit(1);
      }
    }
    count++;
  }
}

static unsigned decode_one(const int *bits, double eps, double *lratio,
                           char *dblk, char *pchk, double *bitpr, int *valid)
{
  int i;
  unsigned iters;
  for (i = 0; i < N; i++)
  { lratio[i] = bits[i] == 1 ? (1 - eps) / eps : eps / (1 - eps);
  }
  iters = prprp_decode(H, lratio, dblk, pchk, bitpr);
  *valid = check(H, dblk, pchk) == 0;
  return iters;
}

int main(int argc, char **argv)
{
  char *pchk_file, *rec_file, *dec_file, *stats_file;
  double eps;
  int batch, warmup, n_blocks, n_calls, b, k, i;
  int *received;
  char *decoded, *pchk;
  double *lratio, *bitpr;
  unsigned *iterations;
  int *valid;
  long long *call_ns;
  long long total_ns = 0;
  FILE *f;

  if (argc != 9)
  { fprintf(stderr,
      "Usage: ldpc_time pchk received eps max-iter batch warmup decoded stats\n");
    return 1;
  }
  pchk_file = argv[1];
  rec_file = argv[2];
  eps = atof(argv[3]);
  max_iter = atoi(argv[4]);
  batch = atoi(argv[5]);
  warmup = atoi(argv[6]);
  dec_file = argv[7];
  stats_file = argv[8];
  if (max_iter == 0 || batch <= 0 || warmup < 0 || eps < 0 || eps > 1)
  { fprintf(stderr, "Bad arguments\n");
    return 1;
  }

  dec_method = Prprp;
  table = 0;
  read_pchk(pchk_file);
  n_blocks = read_received(rec_file, N, &received);
  if (n_blocks % batch != 0)
  { fprintf(stderr, "Number of blocks (%d) is not a multiple of batch (%d)\n",
            n_blocks, batch);
    return 1;
  }
  n_calls = n_blocks / batch;

  decoded = chk_alloc((size_t)n_blocks * N, sizeof *decoded);
  lratio = chk_alloc(N, sizeof *lratio);
  bitpr = chk_alloc(N, sizeof *bitpr);
  pchk = chk_alloc(M, sizeof *pchk);
  iterations = chk_alloc(n_blocks, sizeof *iterations);
  valid = chk_alloc(n_blocks, sizeof *valid);
  call_ns = chk_alloc(n_calls, sizeof *call_ns);

  for (k = 0; k < warmup; k++)
  { int dummy;
    block_no = k % n_blocks;
    decode_one(received + (size_t)block_no * N, eps, lratio,
               decoded + (size_t)block_no * N, pchk, bitpr, &dummy);
  }

  for (b = 0; b < n_calls; b++)
  { long long t0, t1;
    t0 = now_ns();
    for (k = 0; k < batch; k++)
    { int j = b * batch + k;
      block_no = j;
      iterations[j] = decode_one(received + (size_t)j * N, eps, lratio,
                                 decoded + (size_t)j * N, pchk, bitpr, &valid[j]);
    }
    t1 = now_ns();
    call_ns[b] = t1 - t0;
    total_ns += call_ns[b];
  }

  f = fopen(dec_file, "w");
  if (f == NULL)
  { fprintf(stderr, "Can't create %s\n", dec_file);
    return 1;
  }
  for (k = 0; k < n_blocks; k++)
  { for (i = 0; i < N; i++) fputc('0' + decoded[(size_t)k * N + i], f);
    fputc('\n', f);
  }
  fclose(f);

  f = fopen(stats_file, "w");
  if (f == NULL)
  { fprintf(stderr, "Can't create %s\n", stats_file);
    return 1;
  }
  fprintf(f, "n_blocks %d\nbatch %d\nn_calls %d\nwarmup %d\nmax_iter %d\n",
          n_blocks, batch, n_calls, warmup, max_iter);
  fprintf(f, "eps %.17g\ntotal_ns %lld\n", eps, total_ns);
  fprintf(f, "call_ns");
  for (b = 0; b < n_calls; b++) fprintf(f, " %lld", call_ns[b]);
  fprintf(f, "\niterations");
  for (k = 0; k < n_blocks; k++) fprintf(f, " %u", iterations[k]);
  fprintf(f, "\nvalid");
  for (k = 0; k < n_blocks; k++) fprintf(f, " %d", valid[k]);
  fprintf(f, "\n");
  fclose(f);
  return 0;
}
