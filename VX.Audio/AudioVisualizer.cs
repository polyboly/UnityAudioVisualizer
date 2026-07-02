using UnityEngine;
using UnityEngine.VFX;
using Unity.Mathematics;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Burst;
using Unity.Jobs;
using UnityEngine.Rendering;
using Voxell.Inspector;
using Voxell.Mathx;

namespace Voxell.Audio
{
    public partial class AudioCore
    {
        [Header("Audio Visualizer Settings")]
        public AudioSource audioSource;
        public AudioProfile audioProfile;
        public AudioProcessor audioProcessor;

        public VisualEffect audioVFX;
        public MeshFilter meshFilter;
        public Mesh sampleMesh;
        [Tooltip("Damping value to multiply the velocity of each triangles each frame.")]
        [Range(0, 1)]
        public float velocityMultiplier = 0.95f;
        [Tooltip("Maximum mesh/audio updates per second. Set to 0 to update every rendered frame.")]
        [Min(0)]
        public float maxVisualizerUpdatesPerSecond = 50.0f;
        public int batchSize = 128;
        [InspectOnly] public int totalTriangles;

        private Mesh modifiedSampleMesh;
        private NativeArray<float3> normals;
        private NativeArray<int> triangles;
        private NativeArray<float> samples;
        private NativeArray<int> bandDistribution;
        private NativeArray<float3> vertices;
        private NativeArray<float> prevBands;
        private NativeArray<float> bandVelocities;
        private bool initialized;
        private float nextVisualizerUpdateTime;
        private float lastVisualizerUpdateTime;

        private void InitAudioVisualizer()
        {
            initialized = false;
            if (!ValidateAudioVisualizer()) return;

            totalTriangles = (int)sampleMesh.GetIndexCount(0) / 3;
            audioProfile.bandSize = totalTriangles;

            audioProcessor = new AudioProcessor(ref audioSource, ref audioProfile);

            modifiedSampleMesh = CreateTriangleSeparatedMesh(sampleMesh);
            audioVFX.SetMesh(VFXPropertyId.mesh_sampleMesh, modifiedSampleMesh);
            audioVFX.SetInt(VFXPropertyId.int_triangleCount, totalTriangles);
            modifiedSampleMesh.MarkDynamic();
            meshFilter.mesh = modifiedSampleMesh;

            Mesh.MeshDataArray sampleMeshData = Mesh.AcquireReadOnlyMeshData(modifiedSampleMesh);
            MeshUtil.NativeGetNormals(sampleMeshData[0], out normals, Allocator.Persistent);
            MeshUtil.NativeGetIndices(sampleMeshData[0], out triangles, Allocator.Persistent);
            MeshUtil.NativeGetVertices(sampleMeshData[0], out vertices, Allocator.Persistent);

            samples = new NativeArray<float>(audioProfile.sampleSize, Allocator.Persistent);
            bandDistribution = new NativeArray<int>(audioProfile.bandSize + 1, Allocator.Persistent);
            bandDistribution.CopyFrom(audioProcessor.bandDistribution);

            prevBands = new NativeArray<float>(totalTriangles, Allocator.Persistent);
            bandVelocities = new NativeArray<float>(totalTriangles, Allocator.Persistent);

            sampleMeshData.Dispose();

            int[] seqArray = MathUtil.GenerateSeqArray(totalTriangles);
            MathUtil.ShuffleArray<int>(ref seqArray);

            NativeArray<int> trianglesCopy = new NativeArray<int>(triangles, Allocator.Temp);
            try
            {
                for (int s = 0; s < seqArray.Length; s++)
                {
                    triangles[s * 3] = trianglesCopy[seqArray[s] * 3];
                    triangles[s * 3 + 1] = trianglesCopy[seqArray[s] * 3 + 1];
                    triangles[s * 3 + 2] = trianglesCopy[seqArray[s] * 3 + 2];
                }
            }
            finally
            {
                trianglesCopy.Dispose();
            }

            initialized = true;
            nextVisualizerUpdateTime = 0.0f;
            lastVisualizerUpdateTime = 0.0f;
        }

        private void UpdateAudioVisualizer()
        {
            if (!initialized) return;

            float currentTime = Time.time;
            if (maxVisualizerUpdatesPerSecond > 0.0f)
            {
                if (currentTime < nextVisualizerUpdateTime) return;
                nextVisualizerUpdateTime = currentTime + 1.0f / maxVisualizerUpdatesPerSecond;
            }

            float visualizerDeltaTime = lastVisualizerUpdateTime > 0.0f
                ? currentTime - lastVisualizerUpdateTime
                : Time.deltaTime;
            lastVisualizerUpdateTime = currentTime;

            audioProcessor.SampleSpectrum();
            samples.CopyFrom(audioProcessor.samples);

            AudioMeshVisualizer audioMeshVisualizer = new AudioMeshVisualizer
            {
                normals = normals,
                triangles = triangles,
                samples = samples,
                bandDistribution = bandDistribution,
                power = audioProfile.power,
                scale = audioProfile.scale,
                inverseBandAverage = audioProcessor.inverseBandAverage,
                vertices = vertices,
                prevBands = prevBands,
                bandVelocities = bandVelocities,
                velocityMultiplier = velocityMultiplier,
                deltaTime = visualizerDeltaTime
            };

            JobHandle jobHandle = audioMeshVisualizer.Schedule<AudioMeshVisualizer>(totalTriangles, Mathf.Max(1, batchSize));
            jobHandle.Complete();

            modifiedSampleMesh.SetVertices<float3>(
                vertices,
                0,
                vertices.Length,
                MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers);
        }

        void OnDisable()
        {
            initialized = false;
            nextVisualizerUpdateTime = 0.0f;
            lastVisualizerUpdateTime = 0.0f;

            if (normals.IsCreated) normals.Dispose();
            if (triangles.IsCreated) triangles.Dispose();
            if (samples.IsCreated) samples.Dispose();
            if (bandDistribution.IsCreated) bandDistribution.Dispose();
            if (vertices.IsCreated) vertices.Dispose();
            if (prevBands.IsCreated) prevBands.Dispose();
            if (bandVelocities.IsCreated) bandVelocities.Dispose();

            if (modifiedSampleMesh != null)
            {
                if (Application.isPlaying) Destroy(modifiedSampleMesh);
                else DestroyImmediate(modifiedSampleMesh);
                modifiedSampleMesh = null;
            }
        }

        private bool ValidateAudioVisualizer()
        {
            if (audioSource == null || audioProfile == null || audioVFX == null || meshFilter == null || sampleMesh == null)
            {
                Debug.LogError("Audio visualizer is missing one or more required references.", this);
                return false;
            }

            if (sampleMesh.GetIndexCount(0) == 0 || sampleMesh.GetIndexCount(0) % 3 != 0)
            {
                Debug.LogError("Sample mesh must contain triangle indices.", this);
                return false;
            }

            int triangleCount = (int)sampleMesh.GetIndexCount(0) / 3;
            if (audioProfile.sampleSize <= 0 || audioProfile.sampleSize < triangleCount)
            {
                Debug.LogError("Audio profile sample size must be greater than or equal to the mesh triangle count.", this);
                return false;
            }

            return true;
        }

        private static Mesh CreateTriangleSeparatedMesh(Mesh sourceMesh)
        {
            int[] sourceTriangles = sourceMesh.GetTriangles(0);
            Vector3[] sourceVertices = sourceMesh.vertices;
            Vector3[] sourceNormals = sourceMesh.normals;
            Vector2[] sourceUVs = sourceMesh.uv;
            Vector4[] sourceTangents = sourceMesh.tangents;
            Color[] sourceColors = sourceMesh.colors;

            Vector3[] separatedVertices = new Vector3[sourceTriangles.Length];
            Vector3[] separatedNormals = sourceNormals.Length == sourceVertices.Length ? new Vector3[sourceTriangles.Length] : null;
            Vector2[] separatedUVs = sourceUVs.Length == sourceVertices.Length ? new Vector2[sourceTriangles.Length] : null;
            Vector4[] separatedTangents = sourceTangents.Length == sourceVertices.Length ? new Vector4[sourceTriangles.Length] : null;
            Color[] separatedColors = sourceColors.Length == sourceVertices.Length ? new Color[sourceTriangles.Length] : null;
            int[] separatedTriangles = new int[sourceTriangles.Length];

            for (int i = 0; i < sourceTriangles.Length; i++)
            {
                int sourceIndex = sourceTriangles[i];
                separatedVertices[i] = sourceVertices[sourceIndex];
                if (separatedNormals != null) separatedNormals[i] = sourceNormals[sourceIndex];
                if (separatedUVs != null) separatedUVs[i] = sourceUVs[sourceIndex];
                if (separatedTangents != null) separatedTangents[i] = sourceTangents[sourceIndex];
                if (separatedColors != null) separatedColors[i] = sourceColors[sourceIndex];
                separatedTriangles[i] = i;
            }

            Mesh mesh = new Mesh { name = $"{sourceMesh.name} Audio Visualizer" };
            if (separatedVertices.Length > ushort.MaxValue)
                mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;

            mesh.vertices = separatedVertices;
            mesh.triangles = separatedTriangles;

            if (separatedNormals != null) mesh.normals = separatedNormals;
            else mesh.RecalculateNormals();

            if (separatedUVs != null) mesh.uv = separatedUVs;
            if (separatedTangents != null) mesh.tangents = separatedTangents;
            if (separatedColors != null) mesh.colors = separatedColors;

            mesh.bounds = sourceMesh.bounds;
            return mesh;
        }
    }

    [BurstCompile]
    public struct AudioMeshVisualizer : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float3> normals;
        [ReadOnly] public NativeArray<int> triangles;

        [ReadOnly] public NativeArray<float> samples;
        [ReadOnly] public NativeArray<int> bandDistribution;
        public float power;
        public float scale;
        public float inverseBandAverage;

        [NativeDisableParallelForRestriction]
        public NativeArray<float3> vertices;

        public NativeArray<float> prevBands;
        public NativeArray<float> bandVelocities;
        public float velocityMultiplier;
        public float deltaTime;

        public void Execute(int index)
        {
            int t0 = triangles[index * 3];
            int t1 = triangles[index * 3 + 1];
            int t2 = triangles[index * 3 + 2];

            float3 normal = normals[t0];

            float band = CreateBand(bandDistribution[index], bandDistribution[index + 1]);
            band = math.pow(math.max(band, 0.0f), power * 0.5f) * scale;

            bandVelocities[index] += band - prevBands[index];
            float magnitude = bandVelocities[index] * deltaTime;
            float3 displacement = normal * magnitude;

            vertices[t0] += displacement;
            vertices[t1] += displacement;
            vertices[t2] += displacement;

            bandVelocities[index] *= velocityMultiplier;
            prevBands[index] += magnitude;
        }

        private float CreateBand(int start, int end)
        {
            float totalFreq = 0.0f;
            for (int b = start; b < end; b++) totalFreq += samples[b];
            return totalFreq * inverseBandAverage;
        }
    }
}
