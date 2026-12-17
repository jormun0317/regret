#include <iostream>
#include <fstream>
#include <curand_kernel.h>

// coded by Acheron 20260927

#define B 12
#define P 8

#define R 80
#define T 40
#define S 54

#define M 60

#define N 6

struct cicada
{
    float wi[R][S], twi[S][R];
    float ws[S][T], dws[S][T];
    float wn[R][T], dwn[R][T], twn[T][R];

    float gt[N + 1][R][T], dgt[R][T], tgt[T][R], dgq[R][T], dgk[R][T], dgv[R][T];

    float qm[N][T][T], dqm[T][T], tqm[T][T];
    float km[N][T][T], dkm[T][T], tkm[T][T];
    float vm[N][T][T], dvm[T][T], tvm[T][T];
    float qn[N][R][T], dqn[R][T];
    float kn[N][R][T], dkn[R][T];
    float vn[N][R][T], dvn[R][T], tvn[T][R];
    float kt[N][T][R];
    float qk[N][R][R], dqk[R][R], tmp[R][R];
    float sm[N][R][R], dsm[R][R], tsm[R][R], tr[R];
    float at[N][R][T], dat[R][T];
    float cn[N][R][T], dcn[R][T];
    float no[N][R][T], dno[R][T], tno[T][R], mu[N][R], se[N][R];

    float fm[N][T][M], dfm[T][M], tfm[M][T];
    float bm[N][M], dbm[M];
    float zm[N][R][M], dzm[R][M];
    float rl[N][R][M], drl[R][M], trl[M][R];
    float ft[N][M][T], dft[M][T], tft[T][M];
    float bt[N][T], dbt[T];
    float zt[N][R][T], dzt[R][T];
    float cm[N][R][T], dcm[R][T];
    float mo[N][R][T], dmo[R][T], um[N][R], es[N][R];

    float fc[T][S], dfc[T][S], tfc[S][T];
    float bi[S], dbi[S];
    float ae[R][S], be[R][S], ce[R][S];
    float wo[R][S], dae[R][S];
    float loss, ratio = 0.001;
};

struct slough
{
    std::string words[S];

    void article(std::string file)
    {
        std::ifstream sink0(file + "/raw.txt", std::ios::in);
        std::ofstream pen0(file + "/txt0.txt", std::ios::out | std::ios::trunc);
        std::string word;
        int i = 0, s = 5;
        while (sink0 >> word)
        {
            for (char letter : word)
                if ('a' <= letter && letter <= 'z')
                    pen0 << letter;
                else if ('A' <= letter && letter <= 'Z')
                    letter += 32, pen0 << letter;
                else if (letter == '\'')
                    pen0 << letter;
                else if (letter == '.' || letter == ',' || letter == '?' || letter == ':')
                    pen0 << ' ' << letter;
                else if (letter == '-')
                    pen0 << ' ' << letter << ' ';
                else
                    continue;
            pen0 << ' ';
            ++i;
            if (!(i % 20))
                pen0 << std::endl;
        }
        sink0.close(), pen0.close();

        std::ifstream sink1(file + "/txt0.txt", std::ios::in);
        std::ofstream pen1(file + "/so.txt", std::ios::out | std::ios::trunc);
        words[0] = ".", words[1] = ",", words[2] = "?", words[3] = ":", words[4] = "-";
        pen1 << ". , ? : - ";
        while (sink1 >> word)
        {
            for (i = 0; i < s; ++i)
                if (word == words[i])
                    break;
            if (i == s)
            {
                words[s] = word, ++s, pen1 << word << ' ';
                if (!(s % 20))
                    pen1 << std::endl;
            }
        }
        pen1 << s;
        std::cout << "S = " << s << std::endl;
        sink1.close(), pen1.close();
    }

    void fill(std::string file)
    {
        std::ifstream glasses0(file + "/so.txt", std::ios::in);
        std::string word;
        for (int s = 0; s < S; ++s)
            glasses0 >> word, words[s] = word;
        glasses0.close();
    }

    int feed(std::string file, std::string fix, cicada *cc)
    {
        int re = 0;
        std::ifstream glasses1(file + "/txt" + fix + ".txt", std::ios::in);
        std::string word;
        while (glasses1 >> word)
        {
            for (int s = 0; s < S; ++s)
                if (word == words[s])
                    cc->wi[re][s] = 1.0;
            ++re;
        }
        glasses1.close();

        std::cout << "\nR > " << re << " training sequence:" << std::endl;
        for (int r = 0; r < re; ++r)
            for (int s = 0; s < S; ++s)
                if (cc->wi[r][s] == 1)
                    std::cout << words[s] << ' ';
        std::cout << std::endl;

        --re;
        for (int r = 0; r < re; ++r)
            for (int s = 0; s < S; ++s)
                cc->wo[r][s] = cc->wi[r + 1][s];
        return re;
    }

    int chirs(std::string file, cicada *cc)
    {
        for (int r = 0; r < R; ++r)
            for (int s = 0; s < S; ++s)
                cc->wi[r][s] = 0, cc->wo[r][s] = 0;

        std::ifstream glasses(file + "/prompts.txt", std::ios::in);
        std::string word;
        int re = 0;
        while (glasses >> word)
            for (int s = 0; s < S; ++s)
                if (word == words[s])
                    cc->wi[re][s] = 1.0, ++re;
        glasses.close();

        std::cout << "prompts: ";
        for (int r = 0; r < re; ++r)
            for (int s = 0; s < S; ++s)
                if (cc->wi[r][s] == 1)
                    std::cout << words[s] << ' ';
        std::cout << ". . ." << std::endl;
        for (int r = 0; r < re; ++r)
            for (int s = 0; s < S; ++s)
                if (cc->wi[r][s] == 1)
                    std::cout << words[s] << ' ';
        return re;
    }

    void grew(cicada *cc, int &re)
    {
        int next;
        float p = 0;
        for (int s = 0; s < S; ++s)
            if (cc->be[re - 1][s] > p)
                next = s, p = cc->be[re - 1][s];
        cc->wi[re][next] = 1.0;
        std::cout << words[next] << ' ';
        ++re;
    }
};

__global__ void shield(cicada *cc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    curandState state;
    if (x < S && y < T)
        curand_init(2531, x, y, &state), cc->ws[x][y] = curand_uniform(&state) - 0.5;
    for (int n = 0; n < N; ++n)
    {
        if (x < T && y < T)
            curand_init(9746 + n * n, x, y, &state), cc->qm[n][x][y] = curand_uniform(&state) - 0.5;
        if (x < T && y < T)
            curand_init(8251 + n * n, x, y, &state), cc->km[n][x][y] = curand_uniform(&state) - 0.5;
        if (x < T && y < T)
            curand_init(9034 + n * n, x, y, &state), cc->vm[n][x][y] = curand_uniform(&state) - 0.5;
        if (x < T && y < M)
            curand_init(4752 + n * n, x, y, &state), cc->fm[n][x][y] = curand_uniform(&state) - 0.5;
        if (x == 0 && y < M)
            curand_init(8152 + n * n, x, y, &state), cc->bm[n][y] = curand_uniform(&state) - 0.5;
        if (x < M && y < T)
            curand_init(7538 + n * n, x, y, &state), cc->ft[n][x][y] = curand_uniform(&state) - 0.5;
        if (x == 0 && y < T)
            curand_init(1773 + n * n, x, y, &state), cc->bt[n][y] = curand_uniform(&state) - 0.5;
    }
    if (x < T && y < S)
        curand_init(6812, x, y, &state), cc->fc[x][y] = curand_uniform(&state) - 0.5;
    if (x == 0 && y < S)
        curand_init(4058, x, y, &state), cc->bi[y] = curand_uniform(&state) - 0.5;
}

__global__ void wi_ws_wn(cicada *cc, int re) // RST
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->wn[x][y] = 0;
        for (int s = 0; s < S; ++s)
            cc->wn[x][y] += cc->wi[x][s] * cc->ws[s][y];
    }
}

__global__ void wn_position(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        if (y % 2)
            cc->wn[x][y] += cos(x / pow(10000, (y - 1.0) / (float)T));
        else
            cc->wn[x][y] += sin(x / pow(10000, (y - 0.0) / (float)T));
    }
}

__global__ void wn_gt(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->gt[0][x][y] = cc->wn[x][y];
}

__global__ void gt_transformer(cicada *cc, int re, int n) // RTT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->qn[n][x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->qn[n][x][y] += cc->gt[n][x][t] * cc->qm[n][t][y];
        cc->kn[n][x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->kn[n][x][y] += cc->gt[n][x][t] * cc->km[n][t][y];
        cc->vn[n][x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->vn[n][x][y] += cc->gt[n][x][t] * cc->vm[n][t][y];
    }
}

__global__ void kn_kt(cicada *cc, int re, int n) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->kt[n][y][x] = cc->kn[n][x][y];
}

__global__ void qn_kt_qk(cicada *cc, int re, int n) // RTR
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
    {
        cc->qk[n][x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->qk[n][x][y] += cc->qn[n][x][t] * cc->kt[n][t][y] / sqrt((float)T); //
        if (y > x)
            cc->qk[n][x][y] -= 1e9;
    }
}

__global__ void qk_sm1(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
        cc->sm[n][x][y] = exp(cc->qk[n][x][y]);
}

__global__ void qk_sm2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
    {
        cc->tr[x] = 0;
        for (int r = 0; r < re; ++r)
            cc->tr[x] += cc->sm[n][x][r];
    }
}

__global__ void qk_sm3(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
        cc->sm[n][x][y] /= cc->tr[x];
}

__global__ void sm_vn_at(cicada *cc, int re, int n) // RRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->at[n][x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->at[n][x][y] += cc->sm[n][x][r] * cc->vn[n][r][y];
    }
}

__global__ void gt_at_cn(cicada *cc, int re, int n) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->cn[n][x][y] = cc->gt[n][x][y] + cc->at[n][x][y];
}

__global__ void cn_no1(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
    {
        cc->mu[n][x] = 0;
        for (int t = 0; t < T; ++t)
            cc->mu[n][x] += cc->cn[n][x][t] / (float)T;
        cc->se[n][x] = 0;
        for (int t = 0; t < T; ++t)
            cc->se[n][x] += (cc->cn[n][x][t] - cc->mu[n][x]) * (cc->cn[n][x][t] - cc->mu[n][x]) / (float)T;
    }
}

__global__ void cn_no2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->no[n][x][y] = (cc->cn[n][x][y] - cc->mu[n][x]) / sqrt(cc->se[n][x] + 1e-6);
}

__global__ void no_fm_zm(cicada *cc, int re, int n) // RTM
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < M)
    {
        cc->zm[n][x][y] = cc->bm[n][y];
        for (int t = 0; t < T; ++t)
            cc->zm[n][x][y] += cc->no[n][x][t] * cc->fm[n][t][y];
    }
}

__global__ void zm_rl(cicada *cc, int re, int n) // RM
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < M)
        cc->rl[n][x][y] = max(cc->zm[n][x][y], 0.0);
}

__global__ void rl_ft_zt(cicada *cc, int re, int n) // RMT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->zt[n][x][y] = cc->bt[n][y];
        for (int m = 0; m < M; ++m)
            cc->zt[n][x][y] += cc->rl[n][x][m] * cc->ft[n][m][y];
    }
}

__global__ void no_zt_cm(cicada *cc, int re, int n) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->cm[n][x][y] = cc->no[n][x][y] + cc->zt[n][x][y];
}

__global__ void cm_mo1(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
    {
        cc->um[n][x] = 0;
        for (int t = 0; t < T; ++t)
            cc->um[n][x] += cc->cm[n][x][t] / (float)T;
        cc->es[n][x] = 0;
        for (int t = 0; t < T; ++t)
            cc->es[n][x] += (cc->cm[n][x][t] - cc->um[n][x]) * (cc->cm[n][x][t] - cc->um[n][x]) / (float)T;
    }
}

__global__ void cm_mo2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->mo[n][x][y] = (cc->cm[n][x][y] - cc->um[n][x]) / sqrt(cc->es[n][x] + 1e-6);
}

__global__ void mo_gt(cicada *cc, int re, int n) //  RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->gt[n + 1][x][y] = cc->mo[n][x][y];
}

__global__ void gt_fc_ae(cicada *cc, int re) // RTS
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
    {
        cc->ae[x][y] = cc->bi[y];
        for (int t = 0; t < T; ++t)
            cc->ae[x][y] += cc->gt[N][x][t] * cc->fc[t][y];
    }
}

__global__ void ae_be1(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
        cc->be[x][y] = exp(cc->ae[x][y]);
}

__global__ void ae_be2(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
    {
        cc->tr[x] = 0;
        for (int s = 0; s < S; ++s)
            cc->tr[x] += cc->be[x][s];
    }
}

__global__ void ae_be3(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
        cc->be[x][y] /= cc->tr[x];
}

__global__ void be_ce(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
        cc->ce[x][y] = -log(cc->be[x][y]);
}

__global__ void cross_entropy(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x == 0 && y == 0)
    {
        cc->loss = 0;
        for (int r = 0; r < re; ++r)
            for (int s = 0; s < S; ++s)
                cc->loss += cc->wo[r][s] * cc->ce[r][s];
        printf("%f -> ", cc->loss);
    }
}

__global__ void gradient(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
        cc->dae[x][y] = cc->be[x][y] - cc->wo[x][y];
}

__global__ void turn1(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->tgt[y][x] = cc->gt[N][x][y];
    if (x < T && y < S)
        cc->tfc[y][x] = cc->fc[x][y];
}

__global__ void turn2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < M)
        cc->trl[y][x] = cc->rl[n][x][y];
    if (x < M && y < T)
        cc->tft[y][x] = cc->ft[n][x][y];
    if (x < re && y < T)
        cc->tno[y][x] = cc->no[n][x][y];
    if (x < T && y < M)
        cc->tfm[y][x] = cc->fm[n][x][y];
    if (x < re && y < re)
        cc->tsm[y][x] = cc->sm[n][x][y];
    if (x < re && y < T)
        cc->tvn[y][x] = cc->vn[n][x][y];
    if (x < T && y < T)
        cc->tqm[y][x] = cc->qm[n][x][y];
    if (x < T && y < T)
        cc->tkm[y][x] = cc->km[n][x][y];
    if (x < T && y < T)
        cc->tvm[y][x] = cc->vm[n][x][y];
    if (x < re && y < T)
        cc->tgt[y][x] = cc->gt[n][x][y];
}

__global__ void turn3(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < S)
        cc->twi[y][x] = cc->wi[x][y];
}

__global__ void tgt_dae_dfc(cicada *cc, int re) // TRS
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < T && y < S)
    {
        cc->dfc[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dfc[x][y] += cc->tgt[x][r] * cc->dae[r][y];
    }
    if (x == 0 && y < S)
    {
        cc->dbi[y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dbi[y] += cc->dae[r][y];
    }
}

__global__ void dae_tfc_dgt(cicada *cc, int re) // RST
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dgt[x][y] = 0;
        for (int s = 0; s < S; ++s)
            cc->dgt[x][y] += cc->dae[x][s] * cc->tfc[s][y];
    }
}

__global__ void dgt_dmo(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dmo[x][y] = cc->dgt[x][y];
}

__global__ void dmo_dcm1(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dcm[x][y] = 0;
}

__global__ void dmo_dcm2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < T; ++j)
                if (i == j)
                    cc->dcm[x][i] += cc->dmo[x][j] / sqrt(cc->es[n][x] + 1e-6) *
                                     (1.0 - 1.0 / (float)T - (cc->cm[n][x][j] - cc->um[n][x]) * (cc->cm[n][x][i] - cc->um[n][x]) / (cc->es[n][x] + 1e-6) / (float)T);
                else
                    cc->dcm[x][i] += cc->dmo[x][j] / sqrt(cc->es[n][x] + 1e-6) *
                                     (0.0 - 1.0 / (float)T - (cc->cm[n][x][j] - cc->um[n][x]) * (cc->cm[n][x][i] - cc->um[n][x]) / (cc->es[n][x] + 1e-6) / (float)T);
}

__global__ void dcm_dzt(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dzt[x][y] = cc->dcm[x][y];
}

__global__ void trl_dzt_dft(cicada *cc, int re) // MRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < M && y < T)
    {
        cc->dft[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dft[x][y] += cc->trl[x][r] * cc->dzt[r][y];
    }
    if (x == 0 && y < T)
    {
        cc->dbt[y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dbt[y] += cc->dzt[r][y];
    }
}

__global__ void dzt_tft_drl(cicada *cc, int re) // RTM
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < M)
    {
        cc->drl[x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->drl[x][y] += cc->dzt[x][t] * cc->tft[t][y];
    }
}

__global__ void drl_dzm(cicada *cc, int re, int n) // RM
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < M)
        if (cc->rl[n][x][y] > 0)
            cc->dzm[x][y] = cc->drl[x][y];
        else
            cc->dzm[x][y] = 0.0;
}

__global__ void tno_dzm_dfm(cicada *cc, int re) // TRM
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < T && y < M)
    {
        cc->dfm[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dfm[x][y] += cc->tno[x][r] * cc->dzm[r][y];
    }
    if (x == 0 && y < M)
    {
        cc->dbm[y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dbm[y] += cc->dzm[r][y];
    }
}

__global__ void dzm_tfm_dno(cicada *cc, int re) // RMT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dno[x][y] = cc->dcm[x][y];
        for (int m = 0; m < M; ++m)
            cc->dno[x][y] += cc->dzm[x][m] * cc->tfm[m][y];
    }
}

__global__ void dno_dcn1(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dcn[x][y] = 0;
}

__global__ void dno_dcn2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < T; ++j)
                if (i == j)
                    cc->dcn[x][i] += cc->dno[x][j] / sqrt(cc->se[n][x] + 1e-6) *
                                     (1.0 - 1.0 / (float)T - (cc->cn[n][x][j] - cc->mu[n][x]) * (cc->cn[n][x][i] - cc->mu[n][x]) / (cc->se[n][x] + 1e-6) / (float)T);
                else
                    cc->dcn[x][i] += cc->dno[x][j] / sqrt(cc->se[n][x] + 1e-6) *
                                     (0.0 - 1.0 / (float)T - (cc->cn[n][x][j] - cc->mu[n][x]) * (cc->cn[n][x][i] - cc->mu[n][x]) / (cc->se[n][x] + 1e-6) / (float)T);
}

__global__ void dcn_dat(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dat[x][y] = cc->dcn[x][y];
}

__global__ void tsm_dat_dvn(cicada *cc, int re) // RRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dvn[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dvn[x][y] += cc->tsm[x][r] * cc->dat[r][y];
    }
}

__global__ void dat_tvn_dsm(cicada *cc, int re) // RTR
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
    {
        cc->dsm[x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->dsm[x][y] += cc->dat[x][t] * cc->tvn[t][y];
    }
}

__global__ void dsm_dqk1(cicada *cc, int re)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
        cc->dqk[x][y] = 0;
}

__global__ void dsm_dqk2(cicada *cc, int re, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y == 0 && x < re)
        for (int i = 0; i < re; ++i)
            for (int j = 0; j < re; ++j)
                if (i == j)
                    cc->dqk[x][i] += cc->dsm[x][j] * cc->sm[n][x][i] * (1.0 - cc->sm[n][x][j]);
                else
                    cc->dqk[x][i] += cc->dsm[x][j] * cc->sm[n][x][i] * (0.0 - cc->sm[n][x][j]);
}

__global__ void dqk_tmp(cicada *cc, int re) // RR
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < re)
        cc->tmp[y][x] = cc->dqk[x][y];
}

__global__ void tmp_qn_dkn(cicada *cc, int re, int n) // RRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dkn[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dkn[x][y] += cc->tmp[x][r] * cc->qn[n][r][y] / sqrt((float)T); //
    }
}

__global__ void dqk_kn_dqn(cicada *cc, int re, int n) // RRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dqn[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dqn[x][y] += cc->dqk[x][r] * cc->kn[n][r][y] / sqrt((float)T); //
    }
}

__global__ void transformer_m(cicada *cc, int re) // TRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < T && y < T)
    {
        cc->dqm[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dqm[x][y] += cc->tgt[x][r] * cc->dqn[r][y];
        cc->dkm[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dkm[x][y] += cc->tgt[x][r] * cc->dkn[r][y];
        cc->dvm[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dvm[x][y] += cc->tgt[x][r] * cc->dvn[r][y];
    }
}

__global__ void transformer_gt(cicada *cc, int re) // RTT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
    {
        cc->dgq[x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->dgq[x][y] += cc->dqn[x][t] * cc->tqm[t][y];
        cc->dgk[x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->dgk[x][y] += cc->dkn[x][t] * cc->tkm[t][y];
        cc->dgv[x][y] = 0;
        for (int t = 0; t < T; ++t)
            cc->dgv[x][y] += cc->dvn[x][t] * cc->tvm[t][y];
        cc->dgt[x][y] = cc->dgq[x][y] + cc->dgk[x][y] + cc->dgv[x][y] + cc->dcn[x][y];
    }
}

__global__ void dgt_dwn(cicada *cc, int re) // RT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < re && y < T)
        cc->dwn[x][y] = cc->dgt[x][y];
}

__global__ void twi_dwn_dws(cicada *cc, int re) // SRT
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < S && y < T)
    {
        cc->dws[x][y] = 0;
        for (int r = 0; r < re; ++r)
            cc->dws[x][y] += cc->twi[x][r] * cc->dwn[r][y];
    }
}

__global__ void descent1(cicada *cc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < T && y < S)
        cc->fc[x][y] -= cc->ratio * cc->dfc[x][y];
    if (x == 0 && y < S)
        cc->bi[y] -= cc->ratio * cc->dbi[y];
}

__global__ void descent2(cicada *cc, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < T && y < T)
        cc->qm[n][x][y] -= cc->ratio * cc->dqm[x][y];
    if (x < T && y < T)
        cc->km[n][x][y] -= cc->ratio * cc->dkm[x][y];
    if (x < T && y < T)
        cc->vm[n][x][y] -= cc->ratio * cc->dvm[x][y];
    if (x < T && y < M)
        cc->fm[n][x][y] -= cc->ratio * cc->dfm[x][y];
    if (x == 0 && y < M)
        cc->bm[n][y] -= cc->ratio * cc->dbm[y];
    if (x < M && y < T)
        cc->ft[n][x][y] -= cc->ratio * cc->dft[x][y];
    if (x == 0 && y < T)
        cc->bt[n][y] -= cc->ratio * cc->dbt[y];
}

__global__ void descent3(cicada *cc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < S && y < T)
        cc->ws[x][y] -= cc->ratio * cc->dws[x][y];
}

void print(cicada *cc, int re)
{
    for (int i = 0; i < T; ++i)
    {
        for (int j = 0; j < T; ++j)
            std::cout << cc->dqm[i][j] << ' ';
        std::cout << std::endl;
    }
}

// /*
int main()
{
    std::string project = "haha";
    slough *so = new slough();

    // so->article(project);
    // return 0;

    dim3 D(B, B), G(P, P);
    cicada *cc_h = new cicada(), *cc_d;
    so->fill(project);
    int re = so->feed(project, "0", cc_h);
    std::cout << "\nloss: ";

    std::ifstream in(project + "/value.bin", std::ios::binary);
    in.read((char *)cc_h, sizeof(*cc_h));
    in.close(); //

    cudaMalloc((void **)&cc_d, sizeof(*cc_h));
    cudaMemcpy(cc_d, cc_h, sizeof(*cc_h), cudaMemcpyHostToDevice);
    // shield<<<D, G>>>(cc_d); //
    for (int i = 0; i < 1000; ++i)
    {
        wi_ws_wn<<<D, G>>>(cc_d, re);
        wn_position<<<D, G>>>(cc_d, re);
        wn_gt<<<D, G>>>(cc_d, re);
        for (int n = 0; n < N; ++n)
        {
            gt_transformer<<<D, G>>>(cc_d, re, n);
            kn_kt<<<D, G>>>(cc_d, re, n);
            qn_kt_qk<<<D, G>>>(cc_d, re, n);
            qk_sm1<<<D, G>>>(cc_d, re, n);
            qk_sm2<<<D, G>>>(cc_d, re, n);
            qk_sm3<<<D, G>>>(cc_d, re, n);
            sm_vn_at<<<D, G>>>(cc_d, re, n);
            gt_at_cn<<<D, G>>>(cc_d, re, n);
            cn_no1<<<D, G>>>(cc_d, re, n);
            cn_no2<<<D, G>>>(cc_d, re, n);

            no_fm_zm<<<D, G>>>(cc_d, re, n);
            zm_rl<<<D, G>>>(cc_d, re, n);
            rl_ft_zt<<<D, G>>>(cc_d, re, n);
            no_zt_cm<<<D, G>>>(cc_d, re, n);
            cm_mo1<<<D, G>>>(cc_d, re, n);
            cm_mo2<<<D, G>>>(cc_d, re, n);
            mo_gt<<<D, G>>>(cc_d, re, n);
        }
        gt_fc_ae<<<D, G>>>(cc_d, re);
        ae_be1<<<D, G>>>(cc_d, re);
        ae_be2<<<D, G>>>(cc_d, re);
        ae_be3<<<D, G>>>(cc_d, re);
        be_ce<<<D, G>>>(cc_d, re);

        if (!(i % 10))
            cross_entropy<<<D, G>>>(cc_d, re);

        gradient<<<D, G>>>(cc_d, re);
        turn1<<<D, G>>>(cc_d, re);
        tgt_dae_dfc<<<D, G>>>(cc_d, re);
        dae_tfc_dgt<<<D, G>>>(cc_d, re);
        descent1<<<D, G>>>(cc_d);
        for (int n = N - 1; n > -1; --n)
        {
            turn2<<<D, G>>>(cc_d, re, n);
            dgt_dmo<<<D, G>>>(cc_d, re);
            dmo_dcm1<<<D, G>>>(cc_d, re);
            dmo_dcm2<<<D, G>>>(cc_d, re, n);
            dcm_dzt<<<D, G>>>(cc_d, re);
            trl_dzt_dft<<<D, G>>>(cc_d, re);
            dzt_tft_drl<<<D, G>>>(cc_d, re);
            drl_dzm<<<D, G>>>(cc_d, re, n);
            tno_dzm_dfm<<<D, G>>>(cc_d, re);
            dzm_tfm_dno<<<D, G>>>(cc_d, re);

            dno_dcn1<<<D, G>>>(cc_d, re);
            dno_dcn2<<<D, G>>>(cc_d, re, n);
            dcn_dat<<<D, G>>>(cc_d, re);
            tsm_dat_dvn<<<D, G>>>(cc_d, re);
            dat_tvn_dsm<<<D, G>>>(cc_d, re);
            dsm_dqk1<<<D, G>>>(cc_d, re);
            dsm_dqk2<<<D, G>>>(cc_d, re, n);
            dqk_tmp<<<D, G>>>(cc_d, re);
            tmp_qn_dkn<<<D, G>>>(cc_d, re, n);
            dqk_kn_dqn<<<D, G>>>(cc_d, re, n);
            transformer_m<<<D, G>>>(cc_d, re);
            transformer_gt<<<D, G>>>(cc_d, re);
            descent2<<<D, G>>>(cc_d, n);
        }
        turn3<<<D, G>>>(cc_d, re);
        dgt_dwn<<<D, G>>>(cc_d, re);
        twi_dwn_dws<<<D, G>>>(cc_d, re);
        descent3<<<D, G>>>(cc_d);

        // cudaMemcpy(cc_h, cc_d, sizeof(*cc_h), cudaMemcpyDeviceToHost);
        // print(cc_h, re);
        // cudaMemcpy(cc_d, cc_h, sizeof(*cc_h), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(cc_h, cc_d, sizeof(*cc_h), cudaMemcpyDeviceToHost);

    std::ofstream out(project + "/value.bin", std::ios::binary);
    out.write((char *)cc_h, sizeof(*cc_h));
    out.close();

    std::cout << "train over\n\n";
}
//*/

/*
int main()
{
   std::string project = "haha";
   slough *so = new slough();

   dim3 D(B, B), G(P, P);
   cicada *cc_h = new cicada(), *cc_d;
   so->fill(project);

   std::ifstream in(project + "/value.bin", std::ios::binary);
   in.read((char *)cc_h, sizeof(*cc_h));
   in.close();
   int re = so->chirs(project, cc_h);

   cudaMalloc((void **)&cc_d, sizeof(*cc_h));
   cudaMemcpy(cc_d, cc_h, sizeof(*cc_h), cudaMemcpyHostToDevice);
   for (int i = 0; i < 75; ++i)
   {
       wi_ws_wn<<<D, G>>>(cc_d, re);
       wn_position<<<D, G>>>(cc_d, re);
       wn_gt<<<D, G>>>(cc_d, re);
       for (int n = 0; n < N; ++n)
       {
           gt_transformer<<<D, G>>>(cc_d, re, n);
           kn_kt<<<D, G>>>(cc_d, re, n);
           qn_kt_qk<<<D, G>>>(cc_d, re, n);
           qk_sm1<<<D, G>>>(cc_d, re, n);
           qk_sm2<<<D, G>>>(cc_d, re, n);
           qk_sm3<<<D, G>>>(cc_d, re, n);
           sm_vn_at<<<D, G>>>(cc_d, re, n);
           gt_at_cn<<<D, G>>>(cc_d, re, n);
           cn_no1<<<D, G>>>(cc_d, re, n);
           cn_no2<<<D, G>>>(cc_d, re, n);

           no_fm_zm<<<D, G>>>(cc_d, re, n);
           zm_rl<<<D, G>>>(cc_d, re, n);
           rl_ft_zt<<<D, G>>>(cc_d, re, n);
           no_zt_cm<<<D, G>>>(cc_d, re, n);
           cm_mo1<<<D, G>>>(cc_d, re, n);
           cm_mo2<<<D, G>>>(cc_d, re, n);
           mo_gt<<<D, G>>>(cc_d, re, n);
       }
       gt_fc_ae<<<D, G>>>(cc_d, re);
       ae_be1<<<D, G>>>(cc_d, re);
       ae_be2<<<D, G>>>(cc_d, re);
       ae_be3<<<D, G>>>(cc_d, re);
       be_ce<<<D, G>>>(cc_d, re);

       cudaMemcpy(cc_h, cc_d, sizeof(*cc_h), cudaMemcpyDeviceToHost);
       so->grew(cc_h, re);
       cudaMemcpy(cc_d, cc_h, sizeof(*cc_h), cudaMemcpyHostToDevice);
   }
   std::cout << std::endl;
}
//*/
