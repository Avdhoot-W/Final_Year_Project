interface LoadingSpinnerProps { message?: string; size?: number; }

export default function LoadingSpinner({ message = 'Loading…', size = 36 }: LoadingSpinnerProps) {
    return (
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 16, padding: 40 }}>
            <div style={{
                width: size, height: size,
                border: '3px solid var(--color-border)',
                borderTopColor: 'var(--color-accent)',
                borderRadius: '50%',
                animation: 'spin 0.8s linear infinite',
            }} />
            <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
            <p style={{ color: 'var(--color-muted)', fontSize: '0.9rem', margin: 0 }}>{message}</p>
        </div>
    );
}

export function ErrorCard({ message }: { message: string }) {
    return (
        <div style={{
            background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.3)',
            borderRadius: 12, padding: '16px 20px', color: '#fca5a5',
            display: 'flex', alignItems: 'center', gap: 12,
        }}>
            <span style={{ fontSize: '1.2rem' }}>⚠️</span>
            <span style={{ fontSize: '0.9rem' }}>{message}</span>
        </div>
    );
}
