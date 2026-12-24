"""Functions used to generate source files during build time"""

import os

import methods


def make_oidn_weights_header(target, source, env):
    entries = []

    with methods.generated_wrapper(str(target[0])) as file:
        for src in source:
            name = os.path.splitext(os.path.basename(str(src)))[0]
            buffer = methods.get_buffer(str(src))
            decomp_size = len(buffer)
            buffer = methods.compress_buffer_zstd(buffer, env)

            file.write(f"""\
inline constexpr unsigned char _oidn_{name}_compressed[] = {{
	{methods.format_buffer(buffer, 1)}
}};

""")
            entries.append(f'{{ "{name}", _oidn_{name}_compressed, {len(buffer)}, {decomp_size} }},')

        entry_lines = "\n\t".join(entries)
        file.write(f"""\
struct _OIDNWeightsFile {{
	const char *name;
	const unsigned char *compressed;
	int compressed_size;
	int uncompressed_size;
}};

inline constexpr _OIDNWeightsFile _oidn_weights_files[] = {{
	{entry_lines}
}};
""")
