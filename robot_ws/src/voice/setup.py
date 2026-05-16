from setuptools import find_packages, setup

package_name = "voice"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="James Coles-Nash",
    maintainer_email="mail@jcnash.com",
    description="Voice pipeline: ReSpeaker capture, openWakeWord, Parakeet STT (ONNX), Ollama/Gemini LLM, Kokoro TTS.",
    license="Proprietary",
    tests_require=["pytest"],
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            f"voice_node = {package_name}.voice_node:main",
            f"llm_service_node = {package_name}.llm_service_node:main",
            f"tts_service_node = {package_name}.tts_service_node:main",
            f"stt_service_node = {package_name}.stt_service_node:main",
        ],
    },
)
