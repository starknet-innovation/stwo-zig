//! Narrow module root for the standalone Fourier experiment. Reuse core arithmetic and geometry unchanged.
pub const fields = @import("fields/mod.zig");
pub const fft = @import("fft.zig");
pub const circle = @import("circle.zig");
pub const utils = @import("utils.zig");
pub const poly = struct {
    pub const circle = struct {
        pub const domain = @import("poly/circle/domain.zig");
        pub const canonic = @import("poly/circle/canonic.zig");
    };
};
