# Third-party notices

## rbtying/shengji

`shengji_bot/engine/rules.pyx` is a Cython port of the move-validation logic in
[rbtying/shengji](https://github.com/rbtying/shengji) by Robert Ying, at commit
[`71f8d43`](https://github.com/rbtying/shengji/tree/71f8d43ee1094fa17206a938ba76813b29e16b0b)
(`mechanics/src/{types,ordered_card,format_match,trick}.rs`). Bidding, scoring and
kitty handling in `shengji_bot/engine/game.pyx` follow the defaults of the same
project. `tools/oracle` links against the original crate to test the port.

The rules themselves are described at <https://robertying.com/shengji/rules.html>.

> The MIT License
>
> Copyright (c) 2020 Robert Ying https://robertying.com
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
> THE SOFTWARE.
