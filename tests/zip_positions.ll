target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

; The identical 2048-float layout used by zipPositions<4,2048>. Launch with
; grid = (8,batch/4), 256 threads per block, nonoverlapping aligned buffers.
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()

define void @zip4(float* noalias readonly %x, <4 x float>* noalias writeonly %y) {
entry:
  %lane = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %block = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %p = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %start = shl i32 %block, 8
  %col = add i32 %start, %lane
  %row = shl i32 %p, 13
  %base = add i32 %row, %col
  %offset = zext i32 %base to i64
  %s0 = getelementptr inbounds float, float* %x, i64 %offset
  %s1 = getelementptr inbounds float, float* %s0, i64 2048
  %s2 = getelementptr inbounds float, float* %s0, i64 4096
  %s3 = getelementptr inbounds float, float* %s0, i64 6144
  %a = load float, float* %s0, align 4
  %b = load float, float* %s1, align 4
  %c = load float, float* %s2, align 4
  %d = load float, float* %s3, align 4
  %v0 = insertelement <4 x float> undef, float %a, i32 0
  %v1 = insertelement <4 x float> %v0, float %b, i32 1
  %v2 = insertelement <4 x float> %v1, float %c, i32 2
  %v3 = insertelement <4 x float> %v2, float %d, i32 3
  %dest = shl i32 %p, 11
  %index = add i32 %dest, %col
  %out = zext i32 %index to i64
  %ptr = getelementptr inbounds <4 x float>, <4 x float>* %y, i64 %out
  store <4 x float> %v3, <4 x float>* %ptr, align 16
  ret void
}

!nvvm.annotations = !{!0}
!0 = !{void (float*, <4 x float>*)* @zip4, !"kernel", i32 1}
!nvvmir.version = !{!1}
!1 = !{i32 2, i32 0, i32 3, i32 2}
