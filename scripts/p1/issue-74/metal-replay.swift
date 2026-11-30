// pmndrs/vdb issue #74: run the MSL that Chrome (Tint) generated for pmndrs/pathtracer's megakernel directly on Metal,
// without Chrome or Dawn. Usage: replay <kernel.msl> <dir with g*.bin> [spp=64] [repeat=2] [mode: batch|each]
// The scene is grey: every pixel of the accumulator must hold r == g == b, and two runs must be equal.
import Foundation
import Metal

let args = CommandLine.arguments
guard args.count >= 3 else { print("usage: replay <kernel.msl> <dir> [spp] [repeat] [batch|each]"); exit(2) }
let source = try! String(contentsOfFile: args[1], encoding: .utf8)
let dir = args[2]
let spp = args.count > 3 ? Int(args[3])! : 64
let repeats = args.count > 4 ? Int(args[4])! : 2
let each = args.count > 5 && args[5] == "each"
let W = 128, H = 128, N = W * H

let device = MTLCreateSystemDefaultDevice()!
print("device: \(device.name)")
let options = MTLCompileOptions()
let env = ProcessInfo.processInfo.environment
if let m = env["MSL_MATH"] { options.mathMode = m == "safe" ? .safe : m == "fast" ? .fast : .relaxed; print("mathMode \(m)") }
if env["MSL_OPT"] == "size" { options.optimizationLevel = .size; print("optimizationLevel size") }
if let v = env["MSL_LANG"] { options.languageVersion = v == "2.4" ? .version2_4 : v == "3.0" ? .version3_0 : v == "3.1" ? .version3_1 : .version3_2; print("language \(v)") }
let library: MTLLibrary
do { library = try device.makeLibrary(source: source, options: options) } catch { print("compile error: \(error)"); exit(1) }
let name = library.functionNames.first { $0.hasPrefix("dawn_entry_point") } ?? library.functionNames[0]
let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: name)!)
let queue = device.makeCommandQueue()!

func load(_ n: String) -> Data { try! Data(contentsOf: URL(fileURLWithPath: "\(dir)/\(n).bin")) }
func buffer(_ d: Data) -> MTLBuffer { d.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: d.count, options: .storageModeShared)! } }
let inputs = ["g0b0", "g0b1", "g0b2", "g1b0"].map { buffer(load($0)) }
let paramsData = load("g2b0")
let pool = buffer(load("g2b16"))
let accumBytes = N * 16 * 4
// Buffer 30: Tint's array-length block, one u32 pad then the byte size of the buffer at each Metal index.
var lengths = [UInt32](repeating: 0, count: 8)
for (i, b) in inputs.enumerated() { lengths[1 + i] = UInt32(b.length) }
lengths[1 + 4] = UInt32(paramsData.count)
lengths[1 + 5] = UInt32(accumBytes)
lengths[1 + 6] = UInt32(pool.length)
let lengthBuffer = device.makeBuffer(bytes: lengths, length: 32, options: .storageModeShared)!
// One parameter record per sample; the third u32 is the sample index.
let params: [MTLBuffer] = (0..<spp).map { s in
    var d = paramsData
    d.withUnsafeMutableBytes { $0.storeBytes(of: UInt32(s), toByteOffset: 8, as: UInt32.self) }
    return buffer(d)
}

var first: [UInt32] = []
for rep in 0..<repeats {
    let accum = device.makeBuffer(length: accumBytes, options: .storageModeShared)!
    memset(accum.contents(), 0, accumBytes)
    var cb = queue.makeCommandBuffer()!
    var enc = cb.makeComputeCommandEncoder()!
    for s in 0..<spp {
        enc.setComputePipelineState(pipeline)
        for (i, b) in inputs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setBuffer(params[s], offset: 0, index: 4)
        enc.setBuffer(accum, offset: 0, index: 5)
        enc.setBuffer(pool, offset: 0, index: 6)
        enc.setBuffer(lengthBuffer, offset: 0, index: 30)
        enc.dispatchThreadgroups(MTLSize(width: W / 8, height: H / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        if each && s + 1 < spp {
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            cb = queue.makeCommandBuffer()!; enc = cb.makeComputeCommandEncoder()!
        }
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let e = cb.error { print("command buffer error: \(e)") }
    let f = accum.contents().bindMemory(to: Float.self, capacity: N * 16)
    let u = accum.contents().bindMemory(to: UInt32.self, capacity: N * 16)
    var unequal = 0, badCount = 0
    var mean = [Double](repeating: 0, count: 3)
    for i in 0..<N {
        if f[4 * i] != f[4 * i + 1] || f[4 * i + 1] != f[4 * i + 2] { unequal += 1 }
        if f[4 * i + 3] != Float(spp) { badCount += 1 }
        for c in 0..<3 { mean[c] += Double(f[4 * i + c]) / Double(N * spp) }
    }
    let words = Array(UnsafeBufferPointer(start: u, count: N * 16))
    var diff = 0
    if rep == 0 { first = words } else { for i in 0..<words.count where words[i] != first[i] { diff += 1 } }
    print(String(format: "run %d: pixels with unequal channels %d of %d, wrong sample count %d, mean %.6f %.6f %.6f, corner %.4f %.4f %.4f %.0f, words different from run 0: %d", rep, unequal, N, badCount, mean[0], mean[1], mean[2], f[0], f[1], f[2], f[3], diff))
}
