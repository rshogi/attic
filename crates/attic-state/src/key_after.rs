use crate::key;
use crate::move_::Move;
use crate::piece::Piece;
use crate::position::Position;

impl Position {
    /// Zobrist key of the position after playing `m`, without mutating `self`.
    #[inline(always)]
    pub fn key_after(&self, m: Move) -> u64 {
        let mover = self.side_to_move();
        let to = m.to_sq();
        let mut bk = self.board_key() ^ key::side();
        let mut hk = self.hand_key();
        if m.is_drop() {
            let kind = m.dropped_piece_kind();
            bk ^= key::psq(Piece::new(kind, mover), to);
            hk = hk.wrapping_sub(key::hand_step(mover, kind));
        } else {
            let piece_after = m.moved_piece_after();
            let piece_before = if m.is_promote() {
                Piece::new(piece_after.kind, piece_after.color)
            } else {
                piece_after
            };
            bk ^= key::psq(piece_before, m.from_sq()) ^ key::psq(piece_after, to);
            if let Some(cap) = self.board().get(to) {
                bk ^= key::psq(cap, to);
                hk = hk.wrapping_add(key::hand_step(mover, cap.kind));
            }
        }
        bk ^ hk
    }
}
