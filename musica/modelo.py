"""
musica/modelo.py - Modelo generativo: transformer decodificador (tipo GPT) sobre los eventos de musica/tokens.py.

Pequeño a propósito (≈4 M de parámetros): se entrena en CPU en horas y en GPU (CUDA / Apple MPS) en minutos.
El tamaño se puede subir en CONFIG si hay más datos y hardware.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 277
    contexto: int = 512
    d: int = 256
    capas: int = 4
    cabezas: int = 4
    ff: int = 1024
    dropout: float = 0.1


class Bloque(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1 = nn.LayerNorm(c.d)
        self.att = nn.MultiheadAttention(c.d, c.cabezas, dropout=c.dropout, batch_first=True)
        self.n2 = nn.LayerNorm(c.d)
        self.ff = nn.Sequential(nn.Linear(c.d, c.ff), nn.GELU(), nn.Linear(c.ff, c.d), nn.Dropout(c.dropout))

    def forward(self, x, mascara):
        h = self.n1(x)
        a, _ = self.att(h, h, h, attn_mask=mascara, need_weights=False)
        x = x + a
        return x + self.ff(self.n2(x))

    def forward_cache(self, x, cache):
        """Lo mismo que forward() con los MISMOS pesos, pero guardando claves y valores ya calculados
        (generación token a token sin recalcular toda la secuencia)."""
        B, T, D = x.shape
        H = self.att.num_heads
        h = self.n1(x)
        q, k, v = F.linear(h, self.att.in_proj_weight, self.att.in_proj_bias).chunk(3, dim=-1)
        sep = lambda t: t.view(B, -1, H, D // H).transpose(1, 2)
        q, k, v = sep(q), sep(k), sep(v)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        n_prev = k.shape[2] - T
        if T > 1:
            m = torch.ones(T, k.shape[2], dtype=torch.bool, device=x.device).tril(diagonal=n_prev)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.att.out_proj(a)
        return x + self.ff(self.n2(x)), (k, v)


class Compositor(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.pos = nn.Embedding(c.contexto, c.d)
        self.drop = nn.Dropout(c.dropout)
        self.bloques = nn.ModuleList([Bloque(c) for _ in range(c.capas)])
        self.norm = nn.LayerNorm(c.d)
        self.salida = nn.Linear(c.d, c.vocab, bias=False)
        self.salida.weight = self.emb.weight          # pesos compartidos
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        h = self.drop(self.emb(x) + self.pos(pos))
        mascara = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        for b in self.bloques:
            h = b(h, mascara)
        return self.salida(self.norm(h))

    @torch.no_grad()
    def paso(self, x, cache=None):
        """Logits del último token de x (1, T) usando y actualizando la caché. Las posiciones siguen a la caché."""
        n_prev = 0 if cache is None else cache[0][0].shape[2]
        pos = torch.arange(n_prev, n_prev + x.shape[1], device=x.device)
        h = self.emb(x) + self.pos(pos)
        nueva = []
        for i, b in enumerate(self.bloques):
            h, kv = b.forward_cache(h, None if cache is None else cache[i])
            nueva.append(kv)
        return self.salida(self.norm(h[:, -1])), nueva

    def perdida(self, x, y, pad: int = 0):
        logits = self(x)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=pad)

    def parametros(self) -> int:
        return sum(p.numel() for p in self.parameters())


def dispositivo() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def guardar(ruta, modelo: Compositor, opt=None, paso: int = 0, extra: dict | None = None):
    import os
    tmp = str(ruta) + ".tmp"
    torch.save({"config": asdict(modelo.c), "pesos": modelo.state_dict(),
                "opt": opt.state_dict() if opt is not None else None, "paso": paso, "extra": extra or {},
                "rng": torch.get_rng_state()}, tmp)
    os.replace(tmp, ruta)           # escritura atómica: un corte no deja un checkpoint roto


def cargar(ruta, disp: str = "cpu"):
    ck = torch.load(ruta, map_location=disp, weights_only=False)
    m = Compositor(Config(**ck["config"])).to(disp)
    m.load_state_dict(ck["pesos"])
    return m, ck


def tasa(paso: int, total: int, base: float, calentamiento: int = 200) -> float:
    if paso < calentamiento:
        return base * (paso + 1) / calentamiento
    p = min(1.0, (paso - calentamiento) / max(1, total - calentamiento))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
