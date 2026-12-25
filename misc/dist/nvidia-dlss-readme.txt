NVIDIA DLSS files
=================

This program comes with software from NVIDIA. If DLSS was included in full, these
files from NVIDIA are next to it:

  Windows: nvngx_*.dll, sl.*.dll and NvLowLatencyVk.dll
  Linux:   libnvidia-ngx-*.so.*

On Linux x86_64, a part of NVIDIA's DLSS SDK (libnvsdk_ngx) is also inside the
program itself, even if none of these files are there. For a Godot engine, that
means the editor, the export templates and every game exported with them. All that
is said here about NVIDIA's files applies to that part too.

These files are NOT open source, and they are NOT covered by the license of the
Godot engine (MIT) or by the license of the game or tool they come with. They
belong to NVIDIA Corporation. NVIDIA neither made nor endorses this program.

The program also works without the files. It only loses DLSS, DLSS Ray
Reconstruction, DLSS Frame Generation and Reflex. AMD's FSR is used instead, and
the engine's own denoiser on graphics cards that support it.


Turning DLSS on and off
-----------------------

In the Godot engine, DLSS is off by default. As long as it is off, the engine does
not load or use any of NVIDIA's files, in the editor or in games, and exported
games do not get them. Only the part inside the Linux program is still there, but
it is not used.

To turn it on for a project, enable Rendering > Streamline > Enable DLSS in the
project settings (rendering/streamline/enable_dlss) and restart the editor. Games
that are then exported for Windows or Linux x86_64 get the files and NVIDIA's
licenses. What is said below about passing the files on applies to these games.


Licenses
--------

  nvidia-dlss-license.txt     NVIDIA RTX SDKs License, for nvngx_*.dll
  nvidia-ngx-license.txt      The same license, for the Linux files
  nvidia-reflex-license.txt   NVIDIA Reflex SDK license, for NvLowLatencyVk.dll
  nvidia-streamline-license.txt, nvidia-streamline-3rd-party-licenses.md
                              For sl.*.dll. NVIDIA publishes Streamline under the
                              MIT license, but sl.dlss_g.dll without its source
                              code.
  nvidia-nis-license.txt      MIT license, for the image scaling in sl.nis.dll


If you pass these files on
--------------------------

This also applies if you export a game with them. It is a summary, and only the
license texts count.

- Pass them on only as a part of a program that does something of its own, never
  by themselves.
- Leave them unchanged, and keep the license texts and this file with them.
- Your own terms have to protect them at least as well as NVIDIA's license does.
- DLSS may only be used on systems with NVIDIA graphics cards.
- Credit NVIDIA and show its marks on the splash screen, in the about box and in
  the credits. NVIDIA wants to see and approve the use of its marks beforehand.
  Reflex has to be credited as well.
- Tell NVIDIA before a commercial release:
  https://developer.nvidia.com/sw-notification
- Don't suggest that NVIDIA sponsors or endorses your program.
- NVIDIA may update these files over the internet. Tell your users.

Two points are not clear in NVIDIA's own documents. Ask NVIDIA if in doubt:

- NvLowLatencyVk.dll: NVIDIA ships it with the release files of Streamline, but
  the Reflex license doesn't name it among the parts that may be passed on.
- nvngx_dlssd.dll and libnvidia-ngx-dlssd.so (Ray Reconstruction): NVIDIA offers
  them for download to everyone, but its integration guide says that the files of
  the "NDA SDK package" must not be in a public release, and that NVIDIA has to be
  asked for a file that may be.


Third-party software in the DLSS files
--------------------------------------

These are the notices from NVIDIA's DLSS Programming Guide.

--------------------------------------------------------------------------------
CURL
COPYRIGHT AND PERMISSION NOTICE

Copyright © 1996 - 2018, Daniel Stenberg, daniel@haxx.se, and many contributors, see the THANKS file.

All rights reserved.

Permission to use, copy, modify, and distribute this software for any purpose with or without fee is
hereby granted, provided that the above copyright notice and this permission notice appear in all
copies.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT OF THIRD PARTY RIGHTS. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall not be used in advertising or
otherwise to promote the sale, use or other dealings in this Software without prior written authorization
of the copyright holder.

--------------------------------------------------------------------------------
8x13 BITMAP FONT
https://courses.cs.washington.edu/courses/cse457/98a/tech/OpenGL/font.c
* (c) Copyright 1993, Silicon Graphics, Inc.
* ALL RIGHTS RESERVED
* Permission to use, copy, modify, and distribute this software for
* any purpose and without fee is hereby granted, provided that the above
* copyright notice appear in all copies and that both the copyright notice
* and this permission notice appear in supporting documentation, and that
* the name of Silicon Graphics, Inc. not be used in advertising
* or publicity pertaining to distribution of the software without specific,
* written prior permission.
*
* THE MATERIAL EMBODIED ON THIS SOFTWARE IS PROVIDED TO YOU "AS-IS"
* AND WITHOUT WARRANTY OF ANY KIND, EXPRESS, IMPLIED OR OTHERWISE,
* INCLUDING WITHOUT LIMITATION, ANY WARRANTY OF MERCHANTABILITY OR
* FITNESS FOR A PARTICULAR PURPOSE. IN NO EVENT SHALL SILICON
* GRAPHICS, INC. BE LIABLE TO YOU OR ANYONE ELSE FOR ANY DIRECT,
* SPECIAL, INCIDENTAL, INDIRECT OR CONSEQUENTIAL DAMAGES OF ANY
* KIND, OR ANY DAMAGES WHATSOEVER, INCLUDING WITHOUT LIMITATION,
* LOSS OF PROFIT, LOSS OF USE, SAVINGS OR REVENUE, OR THE CLAIMS OF
* THIRD PARTIES, WHETHER OR NOT SILICON GRAPHICS, INC. HAS BEEN
* ADVISED OF THE POSSIBILITY OF SUCH LOSS, HOWEVER CAUSED AND ON
* ANY THEORY OF LIABILITY, ARISING OUT OF OR IN CONNECTION WITH THE
* POSSESSION, USE OR PERFORMANCE OF THIS SOFTWARE.

--------------------------------------------------------------------------------
d3dx12.h

https://github.com/microsoft/DirectX-Graphics-Samples/blob/master/Samples/Desktop/D3D12Multithreading/src/d3dx12.h

*     Copyright © 2017 NVIDIA Corporation. All rights reserved.
*
* NOTICE TO USER:
*
* This software is subject to NVIDIA ownership rights under U.S. and international Copyright laws.
*
* This software and the information contained herein are PROPRIETARY and CONFIDENTIAL to NVIDIA
* and are being provided solely under the terms and conditions of an NVIDIA software license agreement
* and / or non-disclosure agreement. Otherwise, you have no rights to use or access this software in any manner.
*
* If not covered by the applicable NVIDIA software license agreement:
* NVIDIA MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THIS SOFTWARE FOR ANY PURPOSE.
* IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
* NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE,
* INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
* IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES,
* OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
* NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOURCE CODE.
*
* U.S. Government End Users.
* This software is a "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT 1995),
* consisting of "commercial computer software" and "commercial computer software documentation"
* as such terms are used in 48 C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government only as a commercial end item.
* Consistent with 48 C.F.R.12.212 and 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995),
* all U.S. Government End Users acquire the software with only those rights set forth herein.
*
* Any use of this software in individual and commercial software must include,
* in the user documentation and internal comments to the code,
* the above Disclaimer (as applicable) and U.S. Government End Users Notice.
*
* Original code by Microsoft Corporation was obtained from
* https://github.com/Microsoft/DirectX-Graphics-Samples/tree/master/Samples/Desktop/D3D12Multithreading
* and licensed under MIT license (below)
* NVIDIA license applies to changes made relative to original code.

* Copyright (c) Microsoft. All rights reserved.
* This code is licensed under the MIT License (MIT).
* THIS CODE IS PROVIDED *AS IS* WITHOUT WARRANTY OF
* ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING ANY
* IMPLIED WARRANTIES OF FITNESS FOR A PARTICULAR
* PURPOSE, MERCHANTABILITY, OR NON-INFRINGEMENT.

--------------------------------------------------------------------------------
xml
https://pugixml.org/license.html

* This library is available to anybody free of charge, under the terms of MIT License:

* Copyright (c) 2006-2018 Arseny Kapoulkine
* Permission is hereby granted, free of charge, to any person obtaining a copy of this
* software and associated documentation files (the "Software"), to deal in the Software
* without restriction, including without limitation the rights to use, copy, modify, merge,
* publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
* to whom the Software is furnished to do so, subject to the following conditions:
* The above copyright notice and this permission notice shall be included in all copies or
* substantial portions of the Software.
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
* PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
* FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
* OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
* This means that you can freely use pugixml in your applications, both open-source and
* proprietary. If you use pugixml in a product, it is sufficient to add an acknowledgment
* like this to the product distribution:
* This software is based on pugixml library (http://pugixml.org). pugixml is Copyright (C)
* 2006-2018 Arseny Kapoulkine.

--------------------------------------------------------------------------------
npy
https://github.com/llohse/libnpy

https://github.com/llohse/libnpy/blob/master/LICENSE

* MIT License

* Copyright (c) 2021 Leon Merten Lohse

* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:

* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.

* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.

--------------------------------------------------------------------------------
stb
https://github.com/nothings/stb/blob/master/LICENSE

/*
* ALTERNATIVE A - MIT License
* Copyright (c) 2017 Sean Barrett
* Permission is hereby granted, free of charge, to any person obtaining a copy of
* this software and associated documentation files (the "Software"), to deal in
* the Software without restriction, including without limitation the rights to
* use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
* of the Software, and to permit persons to whom the Software is furnished to do
* so, subject to the following conditions:
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*/

--------------------------------------------------------------------------------
DirectX-Graphics-Samples

https://github.com/Microsoft/DirectX-Graphics-Samples/tree/master/Samples/Desktop/D3D12Multithreading

/*
* Copyright (c) Microsoft. All rights reserved.
* This code is licensed under the MIT License (MIT).
* THIS CODE IS PROVIDED *AS IS* WITHOUT WARRANTY OF
* ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING ANY
* IMPLIED WARRANTIES OF FITNESS FOR A PARTICULAR
* PURPOSE, MERCHANTABILITY, OR NON-INFRINGEMENT.
*/

--------------------------------------------------------------------------------
Vulkan-Headers

https://github.com/KhronosGroup/Vulkan-Headers/
Copyright 2015-2023 The Khronos Group Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
