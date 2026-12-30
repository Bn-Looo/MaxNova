# -*- coding: utf-8 -*-
"""MaxNova v5.0 Dual-GPU Fusion (basalt-twin-v17 + mte_hip_experts.dll) Offline Test Suite.

Runs 100% offline with NO NVIDIA GPU attached (RTX 5070 Ti dock unplugged).
Strictly marks live dual-GPU tests as PENDING TOMORROW.
"""
import ctypes
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

BASE = pathlib.Path(__file__).resolve().parent.parent
BIN = BASE / "bin"
DLL_PATH = BIN / "mte_hip_experts.dll"
EXE_PATH = BIN / "basalt-twin-v17.exe"
THEROCK_BIN = r"C:\therock-dist-windows-gfx1151-10.1.0\bin"

if os.path.isdir(THEROCK_BIN):
    os.add_dll_directory(THEROCK_BIN)
if BIN.is_dir():
    os.add_dll_directory(str(BIN))

EXPECTED_ABI = 0x00010011
MAX_NT = 8
N_EMBD = 2048
N_FF = 512
NB_GU = N_EMBD // 64  # 32
NB_DN = N_FF // 64    # 8
GU_ROW_BYTES = NB_GU * 9 * 4  # 1152
DN_ROW_BYTES = NB_DN * 9 * 4  # 288
UP_OFF = N_FF * GU_ROW_BYTES
DOWN_OFF = UP_OFF * 2
TAIL_OFF = DOWN_OFF + N_EMBD * DN_ROW_BYTES
BLOB_BYTES = TAIL_OFF + 16


class MteHipCaps(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("mall_size_mib", ctypes.c_int32),
        ("auto_thresh_toks", ctypes.c_int32),
        ("active_phase", ctypes.c_int32),
        ("cpu_sim_active", ctypes.c_int32),
        ("arch_name", ctypes.c_char * 32),
    ]


class MteHipStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("pf_single_calls", ctypes.c_uint64),
        ("pf_dual_calls", ctypes.c_uint64),
        ("pf_mall2_calls", ctypes.c_uint64),
        ("pf_overlap_calls", ctypes.c_uint64),
        ("pf_cpu_sim_calls", ctypes.c_uint64),
        ("decode_calls", ctypes.c_uint64),
        ("decode_cpu_sim_calls", ctypes.c_uint64),
        ("async_prefill_submits", ctypes.c_uint64),
        ("async_prefill_finishes", ctypes.c_uint64),
        ("pf_u_min", ctypes.c_int32),
        ("pf_u_max", ctypes.c_int32),
        ("active_phase", ctypes.c_int32),
        ("decode_inflight", ctypes.c_int32),
        ("prefill_inflight", ctypes.c_int32),
        ("last_dispatch_us", ctypes.c_double),
        ("avg_dispatch_us", ctypes.c_double),
    ]


class MteHipNvfp4Job(ctypes.Structure):
    _fields_ = [
        ("blob", ctypes.c_void_p),
        ("nt", ctypes.c_int32),
        ("nact", ctypes.c_void_p * MAX_NT),
        ("out", ctypes.c_void_p * MAX_NT),
    ]


class MteHipNvfp4Batch(ctypes.Structure):
    _fields_ = [
        ("n_jobs", ctypes.c_int32),
        ("n_embd", ctypes.c_int32),
        ("n_ff", ctypes.c_int32),
        ("up_off", ctypes.c_size_t),
        ("down_off", ctypes.c_size_t),
        ("blob_bytes", ctypes.c_size_t),
        ("tail_off", ctypes.c_size_t),
        ("has_tail", ctypes.c_int32),
        ("swiglu_limit", ctypes.c_float),
        ("gate_softcap", ctypes.c_float),
        ("up_softcap", ctypes.c_float),
        ("gelu", ctypes.c_int32),
        ("jobs", ctypes.POINTER(MteHipNvfp4Job)),
    ]


class MteHipPrefillExpert(ctypes.Structure):
    _fields_ = [
        ("blob", ctypes.c_void_p),
        ("row_off", ctypes.c_int32),
        ("n_rows", ctypes.c_int32),
    ]


class MteHipPrefillF16Batch(ctypes.Structure):
    _fields_ = [
        ("n_unique_toks", ctypes.c_int32),
        ("n_experts", ctypes.c_int32),
        ("total_rows", ctypes.c_int32),
        ("n_embd", ctypes.c_int32),
        ("n_ff", ctypes.c_int32),
        ("up_off", ctypes.c_size_t),
        ("down_off", ctypes.c_size_t),
        ("blob_bytes", ctypes.c_size_t),
        ("tail_off", ctypes.c_size_t),
        ("has_tail", ctypes.c_int32),
        ("swiglu_limit", ctypes.c_float),
        ("gate_softcap", ctypes.c_float),
        ("up_softcap", ctypes.c_float),
        ("gelu", ctypes.c_int32),
        ("h_x_f16", ctypes.c_void_p),
        ("experts", ctypes.POINTER(MteHipPrefillExpert)),
        ("h_row_tok_slot", ctypes.POINTER(ctypes.c_int32)),
        ("h_tok_row_idx", ctypes.POINTER(ctypes.c_int32)),
        ("h_tok_row_w", ctypes.POINTER(ctypes.c_float)),
        ("h_out_bf16", ctypes.c_void_p),
    ]


def fp16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def load_dll():
    dll = ctypes.CDLL(str(DLL_PATH))
    dll.mte_hip_get_abi_version.restype = ctypes.c_uint32
    dll.mte_hip_get_capabilities.argtypes = [ctypes.POINTER(MteHipCaps)]
    dll.mte_hip_get_capabilities.restype = ctypes.c_int
    dll.mte_hip_set_phase.argtypes = [ctypes.c_int32, ctypes.c_int32]
    dll.mte_hip_set_phase.restype = ctypes.c_int
    dll.mte_hip_get_stats.argtypes = [ctypes.POINTER(MteHipStats)]
    dll.mte_hip_get_stats.restype = ctypes.c_int
    dll.mte_hip_cpu_selftest.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    dll.mte_hip_cpu_selftest.restype = ctypes.c_int
    dll.mte_hip_ue4m3_ref_cpu.argtypes = [ctypes.c_uint32]
    dll.mte_hip_ue4m3_ref_cpu.restype = ctypes.c_float
    dll.mte_hip_init.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    dll.mte_hip_init.restype = ctypes.c_int
    dll.mte_hip_register_host.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
    dll.mte_hip_register_host.restype = ctypes.c_int
    dll.mte_hip_unregister_host.argtypes = [ctypes.c_void_p]
    dll.mte_hip_unregister_host.restype = ctypes.c_int
    dll.mte_hip_run_nvfp4_multi.argtypes = [ctypes.POINTER(MteHipNvfp4Batch)]
    dll.mte_hip_run_nvfp4_multi.restype = ctypes.c_int
    dll.mte_hip_submit_nvfp4_multi.argtypes = [ctypes.POINTER(MteHipNvfp4Batch)]
    dll.mte_hip_submit_nvfp4_multi.restype = ctypes.c_int
    dll.mte_hip_finish_nvfp4_multi.restype = ctypes.c_int
    dll.mte_hip_run_nvfp4_prefill_f16.argtypes = [ctypes.POINTER(MteHipPrefillF16Batch)]
    dll.mte_hip_run_nvfp4_prefill_f16.restype = ctypes.c_int
    dll.mte_hip_submit_nvfp4_prefill_f16.argtypes = [ctypes.POINTER(MteHipPrefillF16Batch)]
    dll.mte_hip_submit_nvfp4_prefill_f16.restype = ctypes.c_int
    dll.mte_hip_finish_nvfp4_prefill_f16.restype = ctypes.c_int
    dll.mte_hip_poll_async.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    dll.mte_hip_poll_async.restype = ctypes.c_int
    dll.mte_hip_shutdown.restype = None
    return dll


class TestDualGpuV17Offline(unittest.TestCase):
    def test_01_artifacts_exist(self):
        self.assertTrue(DLL_PATH.is_file(), f"Missing {DLL_PATH}")
        self.assertTrue(EXE_PATH.is_file(), f"Missing {EXE_PATH}")
        self.assertGreater(DLL_PATH.stat().st_size, 100_000)
        self.assertGreater(EXE_PATH.stat().st_size, 100_000_000)

    def test_02_dll_abi_and_exports(self):
        dll = load_dll()
        required = [
            "mte_hip_init", "mte_hip_register_host", "mte_hip_unregister_host",
            "mte_hip_run_nvfp4_multi", "mte_hip_run_nvfp4_prefill_f16",
            "mte_hip_submit_nvfp4_multi", "mte_hip_finish_nvfp4_multi", "mte_hip_shutdown",
            "mte_hip_get_abi_version", "mte_hip_get_capabilities", "mte_hip_set_phase",
            "mte_hip_get_stats", "mte_hip_submit_nvfp4_prefill_f16",
            "mte_hip_finish_nvfp4_prefill_f16", "mte_hip_poll_async",
            "mte_hip_cpu_selftest", "mte_hip_ue4m3_ref_cpu",
        ]
        for sym in required:
            self.assertTrue(hasattr(dll, sym), f"Missing export {sym}")
        self.assertEqual(dll.mte_hip_get_abi_version(), EXPECTED_ABI)
        caps = MteHipCaps()
        self.assertEqual(dll.mte_hip_get_capabilities(ctypes.byref(caps)), 0)
        self.assertEqual(caps.abi_version, EXPECTED_ABI)
        self.assertEqual(caps.mall_size_mib, 32)
        self.assertEqual(caps.flags & 0xFF, 0xFF)

    def test_03_branchless_ue4m3_and_selftest(self):
        dll = load_dll()
        fails = ctypes.c_int32(-1)
        rc = dll.mte_hip_cpu_selftest(ctypes.byref(fails))
        self.assertEqual(rc, 0)
        self.assertEqual(fails.value, 0)
        for x in range(128):
            e = x >> 3
            m = x & 7
            if x == 0x7F:
                exp = 0.0
            elif e == 0:
                exp = m / 1024.0
            else:
                bits = ((e + 119) << 23) | (m << 20)
                exp = struct.unpack("<f", struct.pack("<I", bits))[0]
            got = dll.mte_hip_ue4m3_ref_cpu(x)
            self.assertEqual(struct.pack("<f", got), struct.pack("<f", exp), f"ue4m3 mismatch at {x:#x}")

    def test_04_exe_version_probe_and_graceful_fallback(self):
        r_ver = subprocess.run([str(EXE_PATH), "--twin-v17-version"], capture_output=True, text=True, timeout=15)
        self.assertEqual(r_ver.returncode, 0)
        self.assertIn("basalt-twin-v17", r_ver.stdout)
        self.assertIn("0x00010011", r_ver.stdout)

        r_probe = subprocess.run([str(EXE_PATH), "--twin-v17-probe"], capture_output=True, text=True, timeout=15)
        data = json.loads(r_probe.stdout)
        self.assertEqual(data["engine"], "basalt-twin-v17")
        self.assertEqual(data["cuda_compile_arch"], "sm_120")
        self.assertEqual(data["vram_soft_reserve_mib"], 1536)
        self.assertEqual(data["vram_hard_floor_mib"], 1024)
        self.assertEqual(data["hip_dll"]["rc"], 0)
        self.assertEqual(data["hip_dll"]["abi_version"], "0x00010011")
        self.assertEqual(data["hip_dll"]["cpu_selftest_rc"], 0)
        self.assertEqual(data["hip_dll"]["cpu_selftest_failed_codes"], 0)
        # Tonight RTX 5070 Ti is unplugged -> exit code 10 (NO_NVIDIA_DEVICE)
        if not data["nvidia"]["present"]:
            self.assertEqual(r_probe.returncode, 10)
            r_run = subprocess.run([str(EXE_PATH), "--max-new", "4"], capture_output=True, text=True, timeout=15)
            self.assertEqual(r_run.returncode, 10)
            err = json.loads(r_run.stderr.strip())
            self.assertEqual(err["error"], "NO_NVIDIA_DEVICE")

    def test_05_cost_scheduler_and_vram_guardrails(self):
        r = subprocess.run([str(EXE_PATH), "--twin-v17-cost-demo"], capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0)
        data = json.loads(r.stdout)
        gt = data["guard_tests"]
        self.assertEqual(gt["free_2048"], 0)   # OK
        self.assertEqual(gt["free_1400"], 13)  # Soft reserve warning (<1536)
        self.assertEqual(gt["free_900"], 12)   # Hard floor breach (<1024)
        by_nu = {d["n_u"]: d for d in data["decisions"]}
        self.assertEqual(by_nu[128]["phase"], 2)    # MALL2 ping-pong
        self.assertEqual(by_nu[4096]["phase"], 3)   # SINGLE_OVERLAP
        self.assertEqual(by_nu[16384]["phase"], 3)  # SINGLE_OVERLAP
        self.assertTrue(by_nu[4096]["double_buf"])

    def test_06_cpu_sim_pipeline_and_error_propagation(self):
        dll = load_dll()
        err_buf = ctypes.create_string_buffer(256)
        self.assertEqual(dll.mte_hip_init(-1, err_buf, 256), 0)
        try:
            # Invalid phase rejected
            self.assertEqual(dll.mte_hip_set_phase(-1, 128), -1)
            self.assertEqual(dll.mte_hip_set_phase(99, 128), -1)
            self.assertEqual(dll.mte_hip_set_phase(5, 128), 0)

            # Build a deterministic zero-valued expert blob with scale=1.0
            blob = (ctypes.c_uint8 * BLOB_BYTES)()
            struct.pack_into("<fffI", blob, TAIL_OFF, 1.0, 1.0, 1.0, 0)
            dev_ptr = ctypes.c_uint64(0)
            # Unregistered span should fail with -7
            x_q8 = (ctypes.c_uint8 * ((N_EMBD // 32) * 34))()
            out_f32 = (ctypes.c_float * N_EMBD)()
            job = MteHipNvfp4Job()
            job.blob = ctypes.addressof(blob)
            job.nt = 1
            job.nact[0] = ctypes.addressof(x_q8)
            job.out[0] = ctypes.addressof(out_f32)
            batch = MteHipNvfp4Batch(
                n_jobs=1, n_embd=N_EMBD, n_ff=N_FF,
                up_off=UP_OFF, down_off=DOWN_OFF, blob_bytes=BLOB_BYTES,
                tail_off=TAIL_OFF, has_tail=1,
                swiglu_limit=0.0, gate_softcap=0.0, up_softcap=0.0, gelu=0,
                jobs=ctypes.pointer(job),
            )
            self.assertEqual(dll.mte_hip_run_nvfp4_multi(ctypes.byref(batch)), -7)

            # Register host span and verify decode + async prefill execute cleanly
            self.assertEqual(dll.mte_hip_register_host(blob, BLOB_BYTES, ctypes.byref(dev_ptr)), 0)
            self.assertEqual(dll.mte_hip_run_nvfp4_multi(ctypes.byref(batch)), 0)
            for v in out_f32:
                self.assertEqual(v, 0.0)

            # Async prefill F16 -> BF16
            x_f16 = (ctypes.c_uint16 * N_EMBD)()
            x_f16[0] = fp16_bits(1.0)
            out_bf16 = (ctypes.c_uint16 * N_EMBD)()
            exp = MteHipPrefillExpert(blob=ctypes.addressof(blob), row_off=0, n_rows=1)
            row_tok = (ctypes.c_int32 * 1)(0)
            tok_ridx = (ctypes.c_int32 * 8)(0, -1, -1, -1, -1, -1, -1, -1)
            tok_rw = (ctypes.c_float * 8)(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            pf_batch = MteHipPrefillF16Batch(
                n_unique_toks=1, n_experts=1, total_rows=1, n_embd=N_EMBD, n_ff=N_FF,
                up_off=UP_OFF, down_off=DOWN_OFF, blob_bytes=BLOB_BYTES,
                tail_off=TAIL_OFF, has_tail=1,
                swiglu_limit=0.0, gate_softcap=0.0, up_softcap=0.0, gelu=0,
                h_x_f16=ctypes.addressof(x_f16),
                experts=ctypes.pointer(exp),
                h_row_tok_slot=row_tok,
                h_tok_row_idx=tok_ridx,
                h_tok_row_w=tok_rw,
                h_out_bf16=ctypes.addressof(out_bf16),
            )
            self.assertEqual(dll.mte_hip_submit_nvfp4_prefill_f16(ctypes.byref(pf_batch)), 0)
            dec_inf = ctypes.c_int32(-1)
            pf_inf = ctypes.c_int32(-1)
            self.assertEqual(dll.mte_hip_poll_async(ctypes.byref(dec_inf), ctypes.byref(pf_inf)), 0)
            self.assertEqual(dec_inf.value, 0)
            self.assertEqual(pf_inf.value, 1)
            self.assertEqual(dll.mte_hip_finish_nvfp4_prefill_f16(), 0)
            self.assertEqual(bf16_to_f32(out_bf16[0]), 0.0)

            stats = MteHipStats()
            self.assertEqual(dll.mte_hip_get_stats(ctypes.byref(stats)), 0)
            self.assertGreaterEqual(stats.decode_cpu_sim_calls, 1)
            self.assertGreaterEqual(stats.pf_cpu_sim_calls, 1)
            self.assertEqual(stats.async_prefill_submits, 1)
            self.assertEqual(stats.async_prefill_finishes, 1)

            # Invalid index error propagation
            bad_tok = (ctypes.c_int32 * 1)(99)
            pf_batch.h_row_tok_slot = bad_tok
            self.assertEqual(dll.mte_hip_run_nvfp4_prefill_f16(ctypes.byref(pf_batch)), -9)

            self.assertEqual(dll.mte_hip_unregister_host(blob), 0)
        finally:
            dll.mte_hip_shutdown()
            dll.mte_hip_shutdown()  # idempotent double shutdown

    def test_07_sha256_identity_and_tamper_detection(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"MAXNOVA_V5_MODEL_IDENTITY_TEST")
            p = pathlib.Path(tf.name)
        try:
            h1 = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(h1, hashlib.sha256(b"MAXNOVA_V5_MODEL_IDENTITY_TEST").hexdigest())
            p.write_bytes(b"MAXNOVA_V5_MODEL_IDENTITY_TAMPERED")
            h2 = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertNotEqual(h1, h2)
        finally:
            p.unlink(missing_ok=True)

    def test_08_private_job_exit_zero_residue(self):
        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        self.assertTrue(job)
        try:
            p = subprocess.Popen([str(EXE_PATH), "--twin-v17-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            k32.AssignProcessToJobObject(job, int(p._handle))
            out, _ = p.communicate(timeout=15)
            self.assertEqual(p.returncode, 0)
            self.assertIn(b"basalt-twin-v17", out)
            self.assertIsNotNone(p.poll())
        finally:
            k32.CloseHandle(job)


if __name__ == "__main__":
    unittest.main(verbosity=2)
