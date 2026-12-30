# Third-party notices

Gratwanderung is licensed under the GNU General Public License, version 3 or later (see `LICENSE`). The
release binaries contain code of the following projects. The source code of Eigen and of the GNU C Library is
attached to every release on GitHub. `BUILD-INFO.txt` there names the exact versions and the container they
were built in.

| Component | In which file | How | Licence |
|---|---|---|---|
| [Eigen](https://eigen.tuxfamily.org) (5.0.1 in the 0.1.0 releases) | `gratwanderung` | templates compiled into the engine's Eigen kernel, built with `EIGEN_MPL2_ONLY`, so only its MPL-2.0 parts are used | MPL-2.0 |
| [GNU C Library](https://www.gnu.org/software/libc/) (glibc 2.44 in the 0.1.0 releases) | `gratwanderung` | linked statically | LGPL-2.1-or-later |
| GCC's C++ library and runtime (libstdc++, libgcc) | `gratwanderung` | linked statically | GPL-3.0 with the GCC Runtime Library Exception 3.1 |
| libEGL, libGLESv2 | `gratwanderung-gpu` | linked dynamically: they come from the system's graphics driver and are not part of the release | (the system's) |

`gratwanderung-tune` is a zip of Python files from this project only. It uses the Python standard library
of the system it runs on.

## What this means for you

- **Eigen (MPL-2.0):** the source of the Eigen version used is attached to each release, unchanged.
- **glibc (LGPL-2.1-or-later), static linking:** the LGPL gives you the right to use a changed version of
  the library with this program. The complete source of Gratwanderung is public under the GPL, so you can
  rebuild the engine against any glibc (`make STATIC=1`, see `CONTRIBUTING.md`). The glibc source used for a
  release is attached to it.
- **libstdc++ and libgcc:** the GCC Runtime Library Exception allows them in a binary under any licence.
  Gratwanderung's own licence is the GPL anyway.

The licence texts are in the folder `licenses` of the release archive. They are also at
<https://www.mozilla.org/MPL/2.0/> (MPL-2.0), <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html> (LGPL-2.1) and
<https://www.gnu.org/licenses/gcc-exception-3.1.html> (the GCC Runtime Library Exception).

This file describes how the components are used. It is not legal advice.
