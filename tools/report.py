#!/usr/bin/env python3
"""Markdown tables from out/results/*.json (the numbers of docs/MEASUREMENTS.md)."""
import json, glob, os, sys

def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

R = "out/results/"
print("### Word error rate (FLEURS test, 200 clips of at most 30 s per language, CPU, 4 threads)\n")
print("| Model | Language | clean | 15 dB noise | 5 dB noise | words | speed (x real time) | load | peak RSS |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for m, l in [("moonshine-en", "en"), ("whisper-tiny", "en"), ("moonshine-de", "de"), ("whisper-tiny", "de")]:
    row = []
    meta = None
    for c in ["clean", "15", "5"]:
        v = load(f"{R}wer-{m}-{l}-{c}.json")
        row.append(f"{v['summary']['wer']*100:.1f} %" if v else "-")
        if c == "clean" and v:
            meta = v["summary"]
    if meta:
        print(f"| {m} | {l} | {' | '.join(row)} | {meta['words']} | {1/meta['rtf']:.0f}x | {meta['load_ms']:.0f} ms | {meta['peak_rss_mib']:.0f} MiB |")

def cell(set_, pipe, cond, thr=0.6):
    v = load(f"{R}cmd-{set_}-{pipe}-{cond}.json")
    if not v:
        return "-"
    s = next((x for x in v["scores"] if abs(x["threshold"] - thr) < 1e-4), None)
    if not s:
        return "-"
    p = s["positives"]
    return f"{s['correct']}/{p} ({100*s['correct']/max(p,1):.0f} %), {s['wrong']} wrong, FA {s['false_alarms']}/{s['negatives']}"

print("\n### Commands on recorded words (confidence >= 0.6): correct / positives, wrong command, false alarms on negatives\n")
print("| Set | Pipeline | clean | 15 dB | 5 dB | wait after end of speech (median / p95) |")
print("| --- | --- | --- | --- | --- | --- |")
for set_ in ["speech-commands", "mswc-de", "phrases-en"]:
    for pipe in ["moonshine-text", "moonshine-scored", "moonshine", "whisper"]:
        v = load(f"{R}cmd-{set_}-{pipe}-clean.json")
        lat = f"{v['processing_ms']['median']:.0f} / {v['processing_ms']['p95']:.0f} ms" if v else "-"
        print(f"| {set_} | {pipe} | {cell(set_,pipe,'clean')} | {cell(set_,pipe,'15')} | {cell(set_,pipe,'5')} | {lat} |")

print("\n### Threshold sweep, Moonshine (both routes), clean\n")
print("| Set | threshold | correct | wrong | missed | false alarms |")
print("| --- | --- | --- | --- | --- | --- |")
for set_ in ["speech-commands", "mswc-de"]:
    v = load(f"{R}cmd-{set_}-moonshine-clean.json")
    if v:
        for s in v["scores"]:
            print(f"| {set_} | {s['threshold']:.1f} | {s['correct']}/{s['positives']} | {s['wrong']} | {s['missed']} | {s['false_alarms']}/{s['negatives']} |")

def fires(it, thr):
    return sum(1 for f in it["all_fires"] if f["confidence"] >= thr)

print("\n### Ordinary talk with no command in it (about five minutes each), and noise alone: commands fired at confidence >= 0.6 (>= 0.4 in brackets)\n")
print("| Stream | Pipeline | clean | 15 dB | 5 dB | utterances (clean) |")
print("| --- | --- | --- | --- | --- | --- |")
for set_ in ["stream-en", "stream-de"]:
    for pipe in ["moonshine-text", "moonshine-scored", "moonshine", "whisper"]:
        out = []
        utt = "-"
        for c in ["clean", "15", "5"]:
            v = load(f"{R}cmd-{set_}-{pipe}-{c}.json")
            if v:
                it = v["items"][0]
                out.append(f"{fires(it,0.6)} ({fires(it,0.4)}) in {it['audio_s']/60:.1f} min")
                if c == "clean":
                    utt = str(it["utterances"])
            else:
                out.append("-")
        print(f"| {set_} | {pipe} | {' | '.join(out)} | {utt} |")
for pipe in ["moonshine-text", "moonshine-scored", "moonshine", "whisper"]:
    v = load(f"{R}cmd-noise-{pipe}-clean.json")
    if v:
        for it in v["items"]:
            print(f"| {it['id']} | {pipe} | {fires(it,0.6)} ({fires(it,0.4)}) in {it['audio_s']/60:.0f} min | | | {it['utterances']} |")
